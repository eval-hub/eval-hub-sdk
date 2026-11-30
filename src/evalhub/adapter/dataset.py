"""Read evaluation datasets stored as MLflow artifacts.

The adapter SDK already writes results to MLflow (:mod:`evalhub.adapter.mlflow`).
This module reads the other direction: a provider that keeps its custom
evaluation datasets in MLflow can fetch one from inside ``run_benchmark_job``
instead of shipping it in the image or staging it from a bucket.

Example::

    from evalhub.adapter.mlflow import MlflowClient
    from evalhub.adapter.dataset import MlflowDatasetLoader

    def run_benchmark_job(self, config, callbacks):
        with MlflowClient() as client:
            loader = MlflowDatasetLoader(client)
            rows = loader.load_jsonl(
                experiment_name="my-custom-datasets",
                run_name="qa-pairs-v3",
                artifact_path="datasets/qa_pairs.jsonl",
            )
        # rows is a plain list of dicts; hand it to any framework

The loader returns plain Python objects and never a framework type, so the same
dataset feeds lm-eval, Inspect, or a hand-written loop. The client is injected
rather than built from settings: the caller owns its lifetime, credentials, and
workspace, and nothing here reads the environment.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .mlflow import MLflowAPIError, RunInfo, validate_artifact_path

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .mlflow import MlflowClient

__all__ = [
    "DatasetError",
    "DatasetRunNotFoundError",
    "DatasetArtifactNotFoundError",
    "DatasetPathError",
    "DatasetFormatError",
    "DatasetOptionalDependencyError",
    "DatasetRef",
    "MlflowDatasetLoader",
]


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class DatasetError(Exception):
    """Base class for dataset loading failures."""


class DatasetRunNotFoundError(DatasetError):
    """The experiment or run naming the dataset does not exist."""


class DatasetArtifactNotFoundError(DatasetError):
    """The run exists but holds no artifact at the requested path."""


class DatasetPathError(DatasetError):
    """The artifact path is not a path inside the run's artifact root."""


class DatasetFormatError(DatasetError):
    """The artifact was downloaded but cannot be read as the claimed format."""


class DatasetOptionalDependencyError(DatasetError):
    """A requested conversion needs an optional dependency that is absent."""


# ---------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DatasetRef:
    """Where a dataset lives, in the terms a provider is given.

    Either ``run_id`` alone, or ``experiment_name`` plus ``run_name``. The
    artifact path is relative to the run's artifact root, the same value
    ``MlflowClient.upload_artifact`` takes.
    """

    artifact_path: str
    experiment_name: str = ""
    run_name: str = ""
    run_id: str = ""

    def __post_init__(self) -> None:
        if not self.artifact_path:
            raise ValueError("artifact_path is required")
        if self.run_id:
            return
        if not (self.experiment_name and self.run_name):
            raise ValueError("provide run_id, or both experiment_name and run_name")


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


class MlflowDatasetLoader:
    """Resolve and download datasets held as MLflow run artifacts."""

    def __init__(self, client: MlflowClient) -> None:
        self._client = client

    # -- resolution ------------------------------------------------------

    def resolve_run(
        self,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
    ) -> RunInfo:
        """Find the run holding a dataset.

        A ``run_id`` is used as given. Otherwise the experiment is resolved by
        name and searched for the run name; when several runs share a name —
        which is what re-running a dataset preparation job looks like — the
        most recently started one wins, so the loader follows the newest
        generation without the caller tracking ids.
        """
        if run_id:
            try:
                return self._client.get_run(run_id)
            except MLflowAPIError as err:
                if err.status_code == 404:
                    raise DatasetRunNotFoundError(
                        f"MLflow run {run_id!r} does not exist"
                    ) from err
                raise

        if not (experiment_name and run_name):
            raise ValueError("provide run_id, or both experiment_name and run_name")

        try:
            experiment = self._client.get_experiment_by_name(experiment_name)
        except MLflowAPIError as err:
            # get_experiment_by_name returns None for the documented
            # RESOURCE_DOES_NOT_EXIST only; any other 404 means the same thing
            # to a caller looking for a dataset.
            if err.status_code == 404:
                experiment = None
            else:
                raise
        if experiment is None:
            raise DatasetRunNotFoundError(
                f"MLflow experiment {experiment_name!r} does not exist"
            )

        matches = self._search_by_run_name(experiment.experiment_id, run_name)
        if not matches:
            raise DatasetRunNotFoundError(
                f"MLflow experiment {experiment_name!r} has no run named "
                f"{run_name!r}"
            )
        return max(matches, key=lambda run: run.start_time)

    def resolve_ref(self, ref: DatasetRef) -> RunInfo:
        """Resolve the run a :class:`DatasetRef` names.

        The same resolution the keyword forms use, so a caller that holds the
        location as configuration carries one object instead of repeating three
        keywords at every call.
        """
        return self.resolve_run(
            run_id=ref.run_id,
            experiment_name=ref.experiment_name,
            run_name=ref.run_name,
        )

    def _search_by_run_name(self, experiment_id: str, run_name: str) -> list[RunInfo]:
        """Search an experiment for a run name, across MLflow's two spellings.

        A run name is both a searchable attribute and the ``mlflow.runName``
        tag, and backends disagree about which one the filter grammar accepts.
        The attribute form is tried first because it is the documented one; an
        empty result falls back to the tag form rather than reporting a run
        that plainly exists as missing.
        """
        quoted = _quote_filter_value(run_name)
        for filter_string in (
            f"attributes.run_name = {quoted}",
            f"tags.`mlflow.runName` = {quoted}",
        ):
            runs = self._client.search_runs(
                [experiment_id],
                filter_string=filter_string,
                order_by=["attributes.start_time DESC"],
            )
            if runs:
                return runs
        return []

    # -- download --------------------------------------------------------

    def download(
        self,
        artifact_path: str,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
    ) -> bytes:
        """Download the dataset artifact as raw bytes.

        Existence is settled from the artifact listing before the download is
        attempted. MLflow answers a GET for a missing artifact with 404 on some
        backends and with a 500 whose message embeds the artifact store's own
        errno on others, so matching status codes would either misreport a
        store failure as a missing dataset or the reverse; the listing is
        unambiguous and the message can name the run.
        """
        try:
            artifact_path = validate_artifact_path(artifact_path)
        except ValueError as err:
            # Named distinctly: a path trying to leave the run's root is a
            # rejected request, not a dataset that happens to be missing.
            raise DatasetPathError(str(err)) from err

        run = self.resolve_run(
            run_id=run_id,
            experiment_name=experiment_name,
            run_name=run_name,
        )
        if not self._artifact_exists(run.run_id, artifact_path):
            raise DatasetArtifactNotFoundError(
                f"run {run.run_id!r} has no artifact {artifact_path!r}"
            )
        try:
            return self._client.download_artifact(run.run_id, artifact_path)
        except MLflowAPIError as err:
            # A server that reports a missing artifact as a 404 is still mapped,
            # because the listing and the download can disagree while a run is
            # being written.
            if err.status_code == 404:
                raise DatasetArtifactNotFoundError(
                    f"run {run.run_id!r} has no artifact {artifact_path!r}"
                ) from err
            raise

    def download_ref(self, ref: DatasetRef) -> bytes:
        """Download the dataset a :class:`DatasetRef` names, as raw bytes."""
        return self.download(
            ref.artifact_path,
            run_id=ref.run_id,
            experiment_name=ref.experiment_name,
            run_name=ref.run_name,
        )

    def _artifact_exists(self, run_id: str, artifact_path: str) -> bool:
        """Whether the run lists a file at the artifact path."""
        parent, _, basename = artifact_path.rpartition("/")
        for entry in self._client.list_artifacts(run_id, parent):
            if entry.is_dir:
                continue
            listed = entry.path
            if listed == artifact_path or listed.rsplit("/", 1)[-1] == basename:
                return True
        return False

    def download_to(
        self,
        artifact_path: str,
        destination: str | Path,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
        overwrite: bool = False,
        max_bytes: int | None = None,
    ) -> Path:
        """Stream the dataset artifact to a file and return its path.

        This is the path for a large dataset: nothing is parsed and nothing is
        held in memory, so a file bigger than the pod's limit downloads. Run
        resolution and the existence check are the same as for the parsing
        methods, so a caller still names a dataset by experiment and run name
        rather than tracking a run id.

        The file appears complete or not at all, and an existing destination is
        refused unless ``overwrite=True``; a partially written artifact that
        looks usable is worse than a failed download.
        """
        try:
            artifact_path = validate_artifact_path(artifact_path)
        except ValueError as err:
            raise DatasetPathError(str(err)) from err

        target = Path(destination)
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"{target} already exists; pass overwrite=True to replace it"
            )

        run = self.resolve_run(
            run_id=run_id,
            experiment_name=experiment_name,
            run_name=run_name,
        )
        if not self._artifact_exists(run.run_id, artifact_path):
            raise DatasetArtifactNotFoundError(
                f"run {run.run_id!r} has no artifact {artifact_path!r}"
            )
        try:
            return self._client.download_artifact_to_file(
                run.run_id,
                artifact_path,
                target,
                overwrite=overwrite,
                max_bytes=max_bytes,
            )
        except MLflowAPIError as err:
            # The same mapping download() applies: the listing and the GET can
            # disagree while a run is being written, and a caller catching
            # DatasetError must not have to know that the streaming path leaks a
            # raw API error for the condition the buffered path names.
            if err.status_code == 404:
                raise DatasetArtifactNotFoundError(
                    f"run {run.run_id!r} has no artifact {artifact_path!r}"
                ) from err
            raise

    def download_to_ref(
        self,
        ref: DatasetRef,
        destination: str | Path,
        *,
        overwrite: bool = False,
        max_bytes: int | None = None,
    ) -> Path:
        """Stream the dataset a :class:`DatasetRef` names to a file."""
        return self.download_to(
            ref.artifact_path,
            destination,
            run_id=ref.run_id,
            experiment_name=ref.experiment_name,
            run_name=ref.run_name,
            overwrite=overwrite,
            max_bytes=max_bytes,
        )

    # -- deserialisation -------------------------------------------------

    def load(
        self,
        artifact_path: str,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
    ) -> Any:
        """Download and deserialise, choosing the format from the suffix.

        The path is validated and normalised before the suffix is read, so the
        suffix that chooses the format is the one the download will ask for: a
        path with surrounding whitespace or a redundant ``./`` resolves here the
        same way it resolves in ``load_jsonl``, rather than being refused as an
        unknown format by one entry point and accepted by the other.
        """
        try:
            artifact_path = validate_artifact_path(artifact_path)
        except ValueError as err:
            raise DatasetPathError(str(err)) from err
        lowered = artifact_path.lower()
        if lowered.endswith((".jsonl", ".ndjson")):
            return self.load_jsonl(
                artifact_path,
                run_id=run_id,
                experiment_name=experiment_name,
                run_name=run_name,
            )
        if lowered.endswith(".json"):
            return self.load_json(
                artifact_path,
                run_id=run_id,
                experiment_name=experiment_name,
                run_name=run_name,
            )
        if lowered.endswith(".csv"):
            return self.load_csv(
                artifact_path,
                run_id=run_id,
                experiment_name=experiment_name,
                run_name=run_name,
            )
        raise DatasetFormatError(
            f"cannot infer a format from {artifact_path!r}; use load_jsonl, "
            "load_json, or load_csv explicitly"
        )

    def load_ref(self, ref: DatasetRef) -> Any:
        """Download and deserialise the dataset a :class:`DatasetRef` names.

        The format is chosen from the ref's artifact suffix, exactly as
        :meth:`load` chooses it.
        """
        return self.load(
            ref.artifact_path,
            run_id=ref.run_id,
            experiment_name=ref.experiment_name,
            run_name=ref.run_name,
        )

    def load_jsonl(
        self,
        artifact_path: str,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
    ) -> list[dict[str, Any]]:
        """Read newline-delimited JSON objects into a list of dicts.

        Blank lines are skipped, so a file with a trailing newline reads the
        same as one without. An empty artifact is an empty list, which is a
        valid dataset of no examples rather than a failure.
        """
        content = self.download(
            artifact_path,
            run_id=run_id,
            experiment_name=experiment_name,
            run_name=run_name,
        )
        text = _decode(content, artifact_path)
        rows: list[dict[str, Any]] = []
        # Split on newlines only. str.splitlines() also breaks on U+2028,
        # U+2029, \x0b, \x0c and \x85, all of which are legal unescaped inside a
        # JSON string, so a record containing one would be cut in half and
        # rejected as malformed. json.loads refuses a real control character
        # itself, so nothing invalid is admitted by splitting only here.
        for lineno, line in enumerate(text.split("\n"), start=1):
            if not line.strip():
                continue
            try:
                value = json.loads(line, parse_constant=_reject_json_constant)
            except json.JSONDecodeError as err:
                raise DatasetFormatError(
                    f"{artifact_path} line {lineno} is not valid JSON: {err.msg}"
                ) from err
            except ValueError as err:
                raise DatasetFormatError(
                    f"{artifact_path} line {lineno} is not valid JSON: {err}"
                ) from err
            if not isinstance(value, dict):
                raise DatasetFormatError(
                    f"{artifact_path} line {lineno} is a JSON "
                    f"{type(value).__name__}, expected an object"
                )
            rows.append(value)
        return rows

    def load_json(
        self,
        artifact_path: str,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
    ) -> Any:
        """Read a JSON artifact as plain Python objects.

        Both shapes a dataset takes are returned unchanged: a top-level array
        of records, or a single object (for example one that wraps its records
        in a key). The loader does not guess which key holds the records.
        """
        content = self.download(
            artifact_path,
            run_id=run_id,
            experiment_name=experiment_name,
            run_name=run_name,
        )
        text = _decode(content, artifact_path)
        if not text.strip():
            raise DatasetFormatError(f"{artifact_path} is empty")
        try:
            return json.loads(text, parse_constant=_reject_json_constant)
        except json.JSONDecodeError as err:
            raise DatasetFormatError(
                f"{artifact_path} is not valid JSON: "
                f"{err.msg} (line {err.lineno} column {err.colno})"
            ) from err
        except ValueError as err:
            raise DatasetFormatError(
                f"{artifact_path} is not valid JSON: {err}"
            ) from err

    def load_csv(
        self,
        artifact_path: str,
        *,
        run_id: str = "",
        experiment_name: str = "",
        run_name: str = "",
        as_dataframe: bool = False,
    ) -> Any:
        """Read a CSV artefact into ``list[dict[str, str]]`` or a DataFrame.

        The delimiter is sniffed from the header so ``;``- and tab-separated
        exports work, falling back to a comma when the sample is too small to
        tell. Values are not coerced: a CSV cell is a string, and a provider
        that wants numbers should say so itself rather than inherit whatever
        guess the loader made.

        ``as_dataframe=True`` returns a ``pandas.DataFrame`` and needs pandas,
        which stays an optional dependency; without it the call raises
        :class:`DatasetOptionalDependencyError` and lists the install hint.
        """
        content = self.download(
            artifact_path,
            run_id=run_id,
            experiment_name=experiment_name,
            run_name=run_name,
        )
        text = _decode(content, artifact_path)
        if not text.strip():
            return [] if not as_dataframe else _to_dataframe([])
        # newline="" hands the reader the text untranslated, which is what lets it
        # treat a bare \r as a record separator and still honour a quoted field
        # that spans lines. Without it the stream splits only on \n, so a
        # CR-delimited export arrives as one line and the reader refuses it.
        reader = csv.reader(io.StringIO(text, newline=""), dialect=_sniff_dialect(text))
        try:
            header = next(reader, None)
            if header is None:
                return [] if not as_dataframe else _to_dataframe([])
            _validate_csv_header(header, artifact_path)
            rows: list[dict[str, Any]] = []
            for lineno, record in enumerate(reader, start=2):
                if len(record) != len(header):
                    # DictReader would accept this and key the extra fields
                    # under None, so a mis-shaped dataset would reach the
                    # benchmark as plausible-looking rows.
                    raise DatasetFormatError(
                        f"{artifact_path} line {lineno} has {len(record)} fields, "
                        f"the header has {len(header)}"
                    )
                rows.append(dict(zip(header, record, strict=True)))
        except csv.Error as err:
            raise DatasetFormatError(
                f"{artifact_path} is not valid CSV: {err}"
            ) from err
        if as_dataframe:
            return _to_dataframe(rows)
        return rows


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _validate_csv_header(header: list[str], artifact_path: str) -> None:
    """Refuse a header whose columns cannot become distinct keys.

    The width check accepts `a,a`, and ``dict(zip(header, record))`` then keeps
    only the last value under that key, so a field disappears without a word —
    the same silent loss the width check refuses for extra fields. An empty name
    has no key to land under for the same reason.
    """
    seen: set[str] = set()
    for name in header:
        if not name.strip():
            raise DatasetFormatError(
                f"{artifact_path} header has an empty column name; every column "
                "needs a name to become a key"
            )
        if name in seen:
            raise DatasetFormatError(
                f"{artifact_path} header repeats the column name {name!r}; a "
                "repeated name would keep only its last value"
            )
        seen.add(name)


def _quote_filter_value(value: str) -> str:
    """Quote a run name for an MLflow search filter.

    MLflow's grammar strips the enclosing quotes and does not unescape what is
    inside them (``SearchUtils._trim_ends`` is ``value[1:-1]``), so a
    backslash-escaped quote changes the value being compared: a filter of
    ``'Bob\\'s dataset'`` searches for ``Bob\\'s dataset``, and a run that
    exists is reported as missing. The literal is therefore delimited with
    whichever quote character the name does not contain — double quotes when it
    holds an apostrophe — and a name holding both has no spelling in the
    grammar at all.

    A backslash is passed through unchanged: it is only special when it
    precedes the character delimiting the literal, and that character is
    excluded by construction.
    """
    if "'" not in value:
        return f"'{value}'"
    if '"' not in value:
        return f'"{value}"'
    raise ValueError(
        f"run name {value!r} contains both a single and a double quote and "
        "cannot be written in an MLflow search filter; pass run_id instead"
    )


def _reject_json_constant(name: str) -> Any:
    """Refuse NaN, Infinity, and -Infinity.

    Python's json accepts these by default although JSON does not, and a NaN
    that reaches a benchmark is worse than a parse error: it compares unequal to
    itself, so a mean over rows silently becomes NaN and the report says the
    model scored "nan" rather than that the dataset was malformed.
    """
    raise ValueError(f"{name} is not a valid JSON value")


def _decode(content: bytes, artifact_path: str) -> str:
    try:
        return content.decode("utf-8-sig")
    except UnicodeDecodeError as err:
        raise DatasetFormatError(
            f"{artifact_path} is not UTF-8 text (byte {err.start})"
        ) from err


def _sniff_dialect(sample: str) -> Any:
    try:
        return csv.Sniffer().sniff(sample[:8192], delimiters=",;\t|")
    except csv.Error:
        return csv.excel


def _to_dataframe(rows: list[dict[str, Any]]) -> Any:
    try:
        import pandas as pd  # noqa: PLC0415 - optional dependency
    except ImportError as err:
        raise DatasetOptionalDependencyError(
            "as_dataframe=True requires pandas; install it with "
            "`pip install pandas` or use the default list of dicts"
        ) from err
    return pd.DataFrame(rows)
