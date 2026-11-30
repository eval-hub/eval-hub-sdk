"""Reading custom datasets from MLflow artifacts.

The transport here is a fake MLflow server: it answers the handful of REST
endpoints the client calls and records the requests, so the assertions are
about the contract the SDK emits (paths, bodies, redirects) rather than about a
mocked implementation detail. The companion integration test in
``tests/integration/`` runs the same calls against a real MLflow server, which
is what proves the endpoints are the ones MLflow actually serves.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from evalhub.adapter.dataset import (
    DatasetArtifactNotFoundError,
    DatasetError,
    DatasetFormatError,
    DatasetOptionalDependencyError,
    DatasetPathError,
    DatasetRef,
    DatasetRunNotFoundError,
    MlflowDatasetLoader,
)
from evalhub.adapter.mlflow import (
    _ERROR_BODY_LIMIT,
    MLflowAPIError,
    MlflowClient,
    validate_artifact_path,
)

pytestmark = pytest.mark.unit

EXPERIMENT = {"experiment_id": "7", "name": "my-custom-datasets"}
RUN_ID = "run-1"
ARTIFACT_ROOT = "mlflow-artifacts:/workspaces/ws/7/run-1/artifacts"


def _run(
    run_id: str = RUN_ID,
    run_name: str = "qa-pairs-v3",
    start_time: int = 1000,
    artifact_uri: str = ARTIFACT_ROOT,
) -> dict[str, Any]:
    return {
        "info": {
            "run_id": run_id,
            "experiment_id": "7",
            "run_name": run_name,
            "status": "FINISHED",
            "start_time": start_time,
            "end_time": start_time + 10,
            "artifact_uri": artifact_uri,
            "lifecycle_stage": "active",
        }
    }


class _BrokenStream(httpx.SyncByteStream):
    """A body that yields a first block and then fails mid-transfer."""

    def __init__(self, first: bytes) -> None:
        self._first = first

    def __iter__(self) -> Any:
        yield self._first
        raise httpx.ReadError("connection dropped mid-stream")


class _CountingStream(httpx.SyncByteStream):
    """An endless-looking body that records how much of it was consumed."""

    def __init__(self, blocks: int, block: bytes) -> None:
        self._blocks = blocks
        self._block = block
        self.served = 0

    def __iter__(self) -> Any:
        for _ in range(self._blocks):
            self.served += len(self._block)
            yield self._block


class FakeMlflow(httpx.BaseTransport):
    """A tiny MLflow server: run lookup, run search, and artifact GETs."""

    def __init__(
        self,
        *,
        artifacts: dict[str, bytes] | None = None,
        runs: list[dict[str, Any]] | None = None,
        experiment: dict[str, Any] | None = EXPERIMENT,
        run_info: dict[str, Any] | None = None,
        redirect: bool = False,
        pages: list[list[dict[str, Any]]] | None = None,
        artifact_status: int = 200,
        search_sequence: list[list[dict[str, Any]]] | None = None,
        chunked: bool = False,
        fail_midway: bool = False,
        omit_content_length: bool = False,
        error_body_blocks: int = 0,
        error_body: bytes | None = None,
        on_artifact_get: Callable[[], None] | None = None,
    ) -> None:
        self.artifacts = artifacts or {}
        self.runs = runs if runs is not None else [_run()]
        self.experiment = experiment
        self.run_info = run_info or _run()
        self.redirect = redirect
        self.pages = pages
        self.artifact_status = artifact_status
        self.search_sequence = search_sequence
        self.chunked = chunked
        self.fail_midway = fail_midway
        self.omit_content_length = omit_content_length
        self.error_body_blocks = error_body_blocks
        self.error_body = error_body
        self.on_artifact_get = on_artifact_get
        self.error_body_stream: _CountingStream | None = None
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        self.search_bodies: list[dict[str, Any]] = []
        self.artifact_paths: list[str] = []
        self._served_redirect = False

    def handle_request(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        params = dict(request.url.params)
        body = (
            json.loads(request.read())
            if request.method == "POST" and request.content
            else {}
        )
        self.requests.append((request.method, path, params or body))

        if path.endswith("/experiments/get-by-name"):
            if self.experiment is None:
                return httpx.Response(
                    404,
                    json={
                        "error_code": "RESOURCE_DOES_NOT_EXIST",
                        "message": "no such experiment",
                    },
                )
            return httpx.Response(200, json={"experiment": self.experiment})

        if path.endswith("/runs/get"):
            if (
                params.get("run_id") not in {run["info"]["run_id"] for run in self.runs}
                and params.get("run_id") != self.run_info["info"]["run_id"]
            ):
                return httpx.Response(
                    404,
                    json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "gone"},
                )
            return httpx.Response(200, json={"run": self.run_info})

        if path.endswith("/runs/search"):
            self.search_bodies.append(body)
            if self.search_sequence is not None:
                index = min(len(self.search_bodies) - 1, len(self.search_sequence) - 1)
                return httpx.Response(200, json={"runs": self.search_sequence[index]})
            if self.pages is not None:
                index = 0
                if "page_token" in body:
                    index = int(body["page_token"])
                runs = self.pages[index]
                payload: dict[str, Any] = {"runs": runs}
                if index + 1 < len(self.pages):
                    payload["next_page_token"] = str(index + 1)
                return httpx.Response(200, json=payload)
            return httpx.Response(200, json={"runs": self.runs})

        if path.endswith("/signed/artifact"):
            return httpx.Response(200, content=b"from-the-bucket")

        if path.endswith("/artifacts/list"):
            # Stored keys are bare filenames; a listing under a sub-path reports
            # them qualified, which is what MLflow returns.
            parent = params.get("path", "").rstrip("/")
            files = [
                {
                    "path": f"{parent}/{name}" if parent else name,
                    "is_dir": False,
                    "file_size": len(content),
                }
                for name, content in self.artifacts.items()
            ]
            return httpx.Response(200, json={"files": files, "root_uri": "root"})

        if "/mlflow-artifacts/artifacts/" in path:
            if self.on_artifact_get is not None:
                # Hooks the transfer, so a test can act while it is running.
                self.on_artifact_get()
            # httpx decodes url.path, so routing and artifact-name matching use
            # the decoded form; raw_path is what actually went on the wire, which
            # is where percent-encoding is visible.
            self.artifact_paths.append(request.url.raw_path.decode("ascii"))
            if self.redirect and not self._served_redirect:
                self._served_redirect = True
                return httpx.Response(
                    307,
                    headers={"Location": "https://storage.example/signed/artifact"},
                )
            if path.endswith("/signed/artifact"):
                return httpx.Response(200, content=b"from-the-bucket")
            if self.artifact_status != 200:
                if self.error_body is not None:
                    return httpx.Response(self.artifact_status, content=self.error_body)
                if self.error_body_blocks:
                    # No Content-Length: the point is to see how much of the
                    # stream the client pulls, not how much the server declares.
                    self.error_body_stream = _CountingStream(
                        self.error_body_blocks, b"x" * 65536
                    )
                    return httpx.Response(
                        self.artifact_status, content=self.error_body_stream
                    )
                return httpx.Response(
                    self.artifact_status,
                    json={"error_code": "RESOURCE_DOES_NOT_EXIST", "message": "absent"},
                )
            key = next(
                (name for name in self.artifacts if path.endswith("/" + name)),
                None,
            )
            if key is None:
                return httpx.Response(
                    404,
                    json={
                        "error_code": "RESOURCE_DOES_NOT_EXIST",
                        "message": "artifact absent",
                    },
                )
            body = self.artifacts[key]
            if self.fail_midway:
                return httpx.Response(
                    200,
                    content=_BrokenStream(body[:4]),
                    headers={"Content-Length": str(len(body))},
                )
            if self.chunked:
                return httpx.Response(
                    200,
                    content=iter([body[i : i + 4] for i in range(0, len(body), 4)]),
                )
            if self.omit_content_length:
                return httpx.Response(
                    200, content=iter([body]), headers={"Content-Length": ""}
                )
            return httpx.Response(200, content=body)

        raise AssertionError(f"unexpected request: {request.method} {path}")


def _client(transport: FakeMlflow) -> MlflowClient:
    client = MlflowClient(tracking_uri="http://mlflow")
    client._client.close()
    client._client = httpx.Client(transport=transport)
    return client


# ---------------------------------------------------------------------------
# MlflowClient.download_artifact
# ---------------------------------------------------------------------------


def test_download_reads_the_workspace_scoped_artifact_path() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\n'})
    with _client(transport) as client:
        content = client.download_artifact(RUN_ID, "datasets/qa.jsonl")
    assert content == b'{"q": "a"}\n'
    # The workspace prefix in the run's artifact_uri must survive: dropping it
    # is how an upload silently stores nothing on the multi-tenant fork.
    assert transport.artifact_paths == [
        "/api/2.0/mlflow-artifacts/artifacts/workspaces/ws/7/run-1/artifacts"
        "/datasets/qa.jsonl"
    ]


def test_download_falls_back_to_experiment_and_run_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # MLFLOW_WORKSPACE would add a workspaces/{name}/ segment to the fallback
    # path, so the assertion below would describe the developer's shell instead
    # of the code. The suite must pass with it exported too.
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    transport = FakeMlflow(
        artifacts={"qa.jsonl": b"{}"},
        run_info=_run(artifact_uri="file:///var/mlruns/7/run-1/artifacts"),
    )
    transport.runs = [transport.run_info]
    with _client(transport) as client:
        client.download_artifact(RUN_ID, "qa.jsonl")
    assert transport.artifact_paths == [
        "/api/2.0/mlflow-artifacts/artifacts/7/run-1/artifacts/qa.jsonl"
    ]


def test_download_follows_the_object_store_redirect() -> None:
    transport = FakeMlflow(redirect=True)
    with _client(transport) as client:
        assert client.download_artifact(RUN_ID, "qa.jsonl") == b"from-the-bucket"
    # One artifacts-server GET; the presigned URL is a second hop through the
    # same client, which is why redirect following has to be on.
    assert transport.artifact_paths == [
        "/api/2.0/mlflow-artifacts/artifacts/workspaces/ws/7/run-1/artifacts"
        "/qa.jsonl"
    ]


def test_download_encodes_a_path_that_would_change_the_url() -> None:
    """'#' starts a fragment and '?' a query, so both have to be encoded.

    Neither character is refused by the path validator, and interpolating the
    path as it stands made ``datasets/qa#v2.jsonl`` request ``datasets/qa``.
    """
    transport = FakeMlflow(artifacts={"qa#v2.jsonl": b"hash", "a b.jsonl": b"space"})
    with _client(transport) as client:
        assert client.download_artifact(RUN_ID, "qa#v2.jsonl") == b"hash"
        assert client.download_artifact(RUN_ID, "a b.jsonl") == b"space"
    prefix = "/api/2.0/mlflow-artifacts/artifacts/workspaces/ws/7/run-1/artifacts/"
    assert transport.artifact_paths == [
        f"{prefix}qa%23v2.jsonl",
        f"{prefix}a%20b.jsonl",
    ]


def test_download_of_a_missing_artifact_is_an_api_error_with_404() -> None:
    transport = FakeMlflow(artifacts={})
    with _client(transport) as client:
        with pytest.raises(MLflowAPIError) as excinfo:
            client.download_artifact(RUN_ID, "absent.jsonl")
    assert excinfo.value.status_code == 404


def test_error_body_is_read_only_up_to_the_limit() -> None:
    """A large error body must not be buffered whole.

    ``resp.read()`` would bring all 12.5 MiB of this body into memory before
    anything could truncate it, so a proxy answering a failed download with a
    large body would cost the pod the body's size. The read has to stop at
    ``_ERROR_BODY_LIMIT`` instead.
    """
    transport = FakeMlflow(artifact_status=500, error_body_blocks=200)
    with _client(transport) as client:
        with pytest.raises(MLflowAPIError) as excinfo:
            client.download_artifact(RUN_ID, "qa.jsonl")
    assert excinfo.value.status_code == 500
    # The message falls back to the decoded prefix of the body it did read.
    assert str(excinfo.value).startswith("[UNKNOWN] xxx")
    assert transport.error_body_stream is not None
    served = transport.error_body_stream.served
    assert served > 0
    assert (
        served <= _ERROR_BODY_LIMIT + 65536
    ), f"read {served} bytes of an error body; the limit is {_ERROR_BODY_LIMIT}"


@pytest.mark.parametrize("payload", [b"[]", b"null", b"5", b'"text"'])
def test_a_non_object_error_body_still_raises_the_api_error(
    payload: bytes,
) -> None:
    """A JSON body that is not an object must not raise from the error path.

    ``json.loads`` accepts ``[]``, ``null`` and numbers, and ``.get()`` on those
    raised AttributeError, which bypassed the caller's 404 handling and reported
    an API failure as a programming error.
    """
    transport = FakeMlflow(artifact_status=404, error_body=payload)
    with _client(transport) as client:
        with pytest.raises(MLflowAPIError) as excinfo:
            client.download_artifact(RUN_ID, "qa.jsonl")
    assert excinfo.value.status_code == 404
    assert excinfo.value.error_code == "UNKNOWN"


def test_download_accepts_any_content_type() -> None:
    transport = FakeMlflow(artifacts={"rows.csv": b"a,b\n1,2\n"})
    seen: list[str] = []
    original = transport.handle_request

    def spy(request: httpx.Request) -> httpx.Response:
        if "/mlflow-artifacts/" in request.url.path:
            seen.append(request.headers["accept"])
        return original(request)

    transport.handle_request = spy  # type: ignore[method-assign]
    with _client(transport) as client:
        client.download_artifact(RUN_ID, "rows.csv")
    # The client sends Accept: application/json for the tracking API; a CSV
    # artifact would be refused by a server honouring that header.
    assert seen == ["*/*"]


# ---------------------------------------------------------------------------
# MlflowClient.search_runs
# ---------------------------------------------------------------------------


def test_search_runs_returns_run_info_objects() -> None:
    transport = FakeMlflow()
    with _client(transport) as client:
        runs = client.search_runs(["7"], filter_string="attributes.status = 'FINISHED'")
    assert [run.run_id for run in runs] == [RUN_ID]
    assert runs[0].run_name == "qa-pairs-v3"
    assert runs[0].artifact_uri == ARTIFACT_ROOT
    assert runs[0].start_time == 1000
    body = transport.search_bodies[0]
    assert body["experiment_ids"] == ["7"]
    assert body["filter"] == "attributes.status = 'FINISHED'"
    assert "order_by" not in body


def test_search_runs_omits_an_empty_filter() -> None:
    transport = FakeMlflow()
    with _client(transport) as client:
        client.search_runs(["7", 8])  # type: ignore[list-item]
    body = transport.search_bodies[0]
    assert "filter" not in body
    assert body["experiment_ids"] == ["7", "8"]


def test_search_runs_pages_until_max_results() -> None:
    page = [_run(run_id=f"run-{index}") for index in range(2)]
    transport = FakeMlflow(pages=[page, page, page, page])
    with _client(transport) as client:
        runs = client.search_runs(["7"], max_results=5)
    assert [run.run_id for run in runs] == [
        "run-0",
        "run-1",
        "run-0",
        "run-1",
        "run-0",
    ]
    # Three pages for five rows: the page size follows the remaining allowance.
    assert [body["max_results"] for body in transport.search_bodies] == [5, 3, 1]
    assert "page_token" not in transport.search_bodies[0]
    assert transport.search_bodies[1]["page_token"] == "1"


def test_search_runs_stops_at_the_last_page() -> None:
    transport = FakeMlflow(pages=[[_run()], []])
    with _client(transport) as client:
        assert len(client.search_runs(["7"], max_results=10)) == 1
    # Two pages, because a page carrying a token cannot be known to be last:
    # the follow-up returns no runs and ends the loop.
    assert [body.get("page_token", "") for body in transport.search_bodies] == [
        "",
        "1",
    ]


def test_search_runs_keeps_the_ordering_on_every_page() -> None:
    """An iterator of order clauses must not be consumed by the first page.

    ``order_by`` is typed as an iterable, so a caller can hand over a generator;
    building the body inside the loop would then leave the later pages without
    an ordering, and MLflow would apply its own default (descending start_time).
    """
    page = [_run(run_id=f"run-{index}") for index in range(2)]
    transport = FakeMlflow(pages=[page, page, page])
    with _client(transport) as client:
        client.search_runs(
            ["7"], max_results=5, order_by=(c for c in ["attributes.start_time ASC"])
        )
    assert [body.get("order_by") for body in transport.search_bodies] == [
        ["attributes.start_time ASC"],
        ["attributes.start_time ASC"],
        ["attributes.start_time ASC"],
    ]


def test_search_runs_rejects_empty_arguments() -> None:
    with _client(FakeMlflow()) as client:
        with pytest.raises(ValueError, match="experiment_id"):
            client.search_runs([])
        with pytest.raises(ValueError, match="max_results"):
            client.search_runs(["7"], max_results=0)


# ---------------------------------------------------------------------------
# MlflowDatasetLoader: resolution
# ---------------------------------------------------------------------------


def test_loader_resolves_a_run_id_directly() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\n'})
    with _client(transport) as client:
        loader = MlflowDatasetLoader(client)
        rows = loader.load_jsonl("datasets/qa.jsonl", run_id=RUN_ID)
    assert rows == [{"q": "a"}]
    assert not transport.search_bodies


def test_loader_resolves_experiment_and_run_name() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\n'})
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_jsonl(
            "datasets/qa.jsonl",
            experiment_name="my-custom-datasets",
            run_name="qa-pairs-v3",
        )
    assert rows == [{"q": "a"}]
    assert transport.search_bodies[0]["filter"] == (
        "attributes.run_name = 'qa-pairs-v3'"
    )


def test_loader_falls_back_to_the_run_name_tag() -> None:
    # A backend that does not accept the documented attribute filter answers
    # the first search with nothing and the tag search with the run.
    transport = FakeMlflow(
        artifacts={"qa.jsonl": b'{"q": "a"}\n'},
        search_sequence=[[], [_run()]],
    )
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_jsonl(
            "datasets/qa.jsonl",
            experiment_name="my-custom-datasets",
            run_name="qa-pairs-v3",
        )
    assert rows == [{"q": "a"}]
    assert [body["filter"] for body in transport.search_bodies] == [
        "attributes.run_name = 'qa-pairs-v3'",
        "tags.`mlflow.runName` = 'qa-pairs-v3'",
    ]


def test_loader_prefers_the_newest_run_of_that_name() -> None:
    transport = FakeMlflow(
        artifacts={"qa.jsonl": b'{"q": "new"}\n'},
        runs=[
            _run(run_id="run-old", start_time=100),
            _run(run_id="run-new", start_time=900),
        ],
    )
    with _client(transport) as client:
        run = MlflowDatasetLoader(client).resolve_run(
            experiment_name="my-custom-datasets", run_name="qa-pairs-v3"
        )
    assert run.run_id == "run-new"


def test_loader_reports_an_unknown_experiment() -> None:
    transport = FakeMlflow(experiment=None)
    with _client(transport) as client:
        with pytest.raises(DatasetRunNotFoundError, match="experiment"):
            MlflowDatasetLoader(client).resolve_run(
                experiment_name="absent", run_name="qa-pairs-v3"
            )


def test_loader_reports_an_unknown_run_name() -> None:
    transport = FakeMlflow(runs=[])
    with _client(transport) as client:
        with pytest.raises(DatasetRunNotFoundError, match="no run named"):
            MlflowDatasetLoader(client).resolve_run(
                experiment_name="my-custom-datasets", run_name="absent"
            )


def test_loader_reports_an_unknown_run_id() -> None:
    transport = FakeMlflow()
    with _client(transport) as client:
        with pytest.raises(DatasetRunNotFoundError, match="does not exist"):
            MlflowDatasetLoader(client).resolve_run(run_id="nope")


def test_loader_requires_a_run_reference() -> None:
    with _client(FakeMlflow()) as client:
        with pytest.raises(ValueError, match="run_id"):
            MlflowDatasetLoader(client).resolve_run(experiment_name="only-experiment")


def test_loader_delimits_a_run_name_with_an_apostrophe() -> None:
    """An apostrophe is delimited with double quotes, not backslash-escaped.

    MLflow strips the filter's quotes and does not unescape the value, so
    ``'Bob\\'s dataset'`` would search for the literal backslash and report the
    run as missing. Checked against MLflow's own parser:
    ``SearchUtils.parse_search_filter`` returns ``Bob's dataset`` for the
    double-quoted form and ``Bob\\'s dataset`` for the escaped one.
    """
    transport = FakeMlflow(
        artifacts={"qa.jsonl": b"{}"}, search_sequence=[[], [_run()]]
    )
    with _client(transport) as client:
        MlflowDatasetLoader(client).resolve_run(
            experiment_name="my-custom-datasets", run_name="Bob's dataset"
        )
    # Both spellings the loader tries, since the fallback is a second query.
    assert [body["filter"] for body in transport.search_bodies] == [
        'attributes.run_name = "Bob\'s dataset"',
        'tags.`mlflow.runName` = "Bob\'s dataset"',
    ]


def test_loader_leaves_a_backslash_in_a_run_name_alone() -> None:
    """A backslash needs no escaping: the literal is single-quoted."""
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"})
    with _client(transport) as client:
        MlflowDatasetLoader(client).resolve_run(
            experiment_name="my-custom-datasets", run_name="qa\\release"
        )
    assert transport.search_bodies[0]["filter"] == (
        "attributes.run_name = 'qa\\release'"
    )


def test_loader_refuses_a_run_name_the_filter_grammar_cannot_express() -> None:
    """Both quote characters leave no spelling, so name the route that works.

    Searching for something else would report an existing run as missing; the
    caller is sent to ``run_id`` instead, before any request is made.
    """
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"})
    with _client(transport) as client:
        with pytest.raises(ValueError, match="pass run_id"):
            MlflowDatasetLoader(client).resolve_run(
                experiment_name="my-custom-datasets", run_name='it\'s "quoted"'
            )
    assert transport.search_bodies == []


# ---------------------------------------------------------------------------
# MlflowDatasetLoader: formats
# ---------------------------------------------------------------------------


def test_load_jsonl_skips_blank_lines() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\n\n{"q": "b"}\n'})
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID)
    assert rows == [{"q": "a"}, {"q": "b"}]


def test_load_jsonl_of_an_empty_artifact_is_an_empty_dataset() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b""})
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID) == []


@pytest.mark.parametrize("separator", ["\u2028", "\u2029", "\x85"])
def test_load_jsonl_allows_a_unicode_separator_inside_a_string(
    separator: str,
) -> None:
    """Only a newline ends a record.

    ``str.splitlines()`` also breaks on U+2028, U+2029 and ``\x85``, which are
    legal *unescaped* inside a JSON string, so a question containing one was cut
    in half and reported as malformed JSON. The other characters it treats as
    line breaks (``\x0b``, ``\x0c``) cannot appear unescaped in JSON at all, so
    only these three are reachable.
    """
    row = {"question": f"a{separator}b"}
    # ensure_ascii=False keeps the separator literal, which is the case that
    # breaks: escaped as \u2028 it is a plain six-character escape and always
    # parsed.
    payload = (json.dumps(row, ensure_ascii=False) + "\n").encode()
    transport = FakeMlflow(artifacts={"qa.jsonl": payload})
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID)
    assert rows == [row]


def test_load_jsonl_names_the_bad_line() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\nnot json\n'})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="line 2 is not valid JSON"):
            MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID)


def test_load_jsonl_rejects_a_non_object_line() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b"[1, 2]\n"})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="expected an object"):
            MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID)


def test_load_json_returns_the_document_unchanged() -> None:
    document = {"version": 3, "records": [{"q": "a"}]}
    transport = FakeMlflow(artifacts={"qa.json": json.dumps(document).encode()})
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).load_json("qa.json", run_id=RUN_ID) == (
            document
        )


def test_load_json_rejects_an_empty_or_malformed_document() -> None:
    with _client(FakeMlflow(artifacts={"qa.json": b""})) as client:
        with pytest.raises(DatasetFormatError, match="is empty"):
            MlflowDatasetLoader(client).load_json("qa.json", run_id=RUN_ID)
    with _client(FakeMlflow(artifacts={"qa.json": b'{"a": '})) as client:
        with pytest.raises(DatasetFormatError, match="not valid JSON"):
            MlflowDatasetLoader(client).load_json("qa.json", run_id=RUN_ID)


def test_load_csv_returns_rows_as_strings() -> None:
    transport = FakeMlflow(artifacts={"rows.csv": b"q,a\nhello,42\n"})
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID)
    assert rows == [{"q": "hello", "a": "42"}]


def test_load_csv_sniffs_the_delimiter() -> None:
    transport = FakeMlflow(artifacts={"rows.csv": b"q;a\nhello;42\n"})
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID)
    assert rows == [{"q": "hello", "a": "42"}]


@pytest.mark.parametrize(
    ("payload", "expected"),
    [
        (b"q,a\rhello,42\r", [{"q": "hello", "a": "42"}]),
        (b'q,a\r"one\rtwo",42\r', [{"q": "one\rtwo", "a": "42"}]),
    ],
)
def test_load_csv_reads_carriage_return_records(
    payload: bytes, expected: list[dict[str, str]]
) -> None:
    """A CR-delimited export is valid CSV, including a quoted field with a CR."""
    transport = FakeMlflow(artifacts={"rows.csv": payload})
    with _client(transport) as client:
        rows = MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID)
    assert rows == expected


@pytest.mark.parametrize("payload", [b"a,a\n1,2\n", b"q,answer,q\n1,2,3\n"])
def test_load_csv_refuses_a_repeated_column_name(payload: bytes) -> None:
    """A repeated header name would keep only its last value.

    The width check passes for ``a,a`` / ``1,2`` and ``dict(zip(...))`` then
    returns ``{"a": "2"}``, so ``1`` disappears — the same silent loss the
    width check refuses for extra fields.
    """
    transport = FakeMlflow(artifacts={"rows.csv": payload})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="repeats the column name"):
            MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID)


@pytest.mark.parametrize("payload", [b"a,\n1,2\n", b",b\n1,2\n"])
def test_load_csv_refuses_a_column_without_a_name(payload: bytes) -> None:
    transport = FakeMlflow(artifacts={"rows.csv": payload})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="empty column name"):
            MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID)


@pytest.mark.parametrize(
    "payload",
    [b"a,b\n1,2,3\n", b"a,b,c\n1,2\n", b"a,b\n1\n"],
)
def test_load_csv_refuses_a_row_that_does_not_match_the_header(
    payload: bytes,
) -> None:
    """A ragged row is a malformed dataset, not a dict with a None key.

    ``csv.DictReader`` accepts both shapes silently — extras land under the
    ``None`` key, missing fields become ``None`` — so a mis-shaped dataset would
    otherwise reach the benchmark as plausible-looking rows.
    """
    transport = FakeMlflow(artifacts={"rows.csv": payload})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="fields, the header has"):
            MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID)


@pytest.mark.parametrize(
    "payload",
    [b'{"a": NaN}\n', b'{"a": Infinity}\n', b'{"a": -Infinity}\n'],
)
def test_load_jsonl_refuses_non_standard_json_constants(payload: bytes) -> None:
    """JSON has no NaN or Infinity; a NaN score is worse than a parse error."""
    transport = FakeMlflow(artifacts={"qa.jsonl": payload})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="not a valid JSON value"):
            MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID)


def test_load_json_refuses_non_standard_json_constants() -> None:
    transport = FakeMlflow(artifacts={"qa.json": b'{"a": NaN}'})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="not a valid JSON value"):
            MlflowDatasetLoader(client).load_json("qa.json", run_id=RUN_ID)


def test_load_csv_with_only_a_header_is_an_empty_dataset() -> None:
    transport = FakeMlflow(artifacts={"rows.csv": b"a,b\n"})
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).load_csv("rows.csv", run_id=RUN_ID) == []


def test_load_csv_as_dataframe_needs_pandas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transport = FakeMlflow(artifacts={"rows.csv": b"q,a\nhello,42\n"})
    monkeypatch.setitem(sys.modules, "pandas", None)
    with _client(transport) as client:
        with pytest.raises(DatasetOptionalDependencyError, match="pandas"):
            MlflowDatasetLoader(client).load_csv(
                "rows.csv", run_id=RUN_ID, as_dataframe=True
            )


def test_load_csv_as_dataframe_when_pandas_is_present() -> None:
    pandas = pytest.importorskip("pandas")
    transport = FakeMlflow(artifacts={"rows.csv": b"q,a\nhello,42\n"})
    with _client(transport) as client:
        frame = MlflowDatasetLoader(client).load_csv(
            "rows.csv", run_id=RUN_ID, as_dataframe=True
        )
    assert isinstance(frame, pandas.DataFrame)
    assert frame.to_dict("records") == [{"q": "hello", "a": "42"}]


@pytest.mark.parametrize(
    ("artifact", "expected"),
    [
        ("qa.jsonl", [{"q": "a"}]),
        ("qa.ndjson", [{"q": "a"}]),
        ("qa.json", {"q": "a"}),
        ("qa.csv", [{"q": "a"}]),
    ],
)
def test_load_chooses_the_format_from_the_suffix(artifact: str, expected: Any) -> None:
    payloads = {
        "qa.jsonl": b'{"q": "a"}\n',
        "qa.ndjson": b'{"q": "a"}\n',
        "qa.json": b'{"q": "a"}',
        "qa.csv": b"q\na\n",
    }
    transport = FakeMlflow(artifacts=payloads)
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).load(artifact, run_id=RUN_ID) == expected


@pytest.mark.parametrize(
    ("artifact", "expected"),
    [
        (" qa.jsonl ", [{"q": "a"}]),
        ("./datasets/qa.jsonl", [{"q": "a"}]),
    ],
)
def test_load_normalises_the_path_before_choosing_the_format(
    artifact: str, expected: Any
) -> None:
    """The explicit loaders accept these paths, so load() has to as well.

    Reading the suffix from the raw argument made ``"qa.jsonl "`` an unknown
    format even though ``load_jsonl("qa.jsonl ")`` resolves it to ``qa.jsonl``.
    """
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\n'})
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).load(artifact, run_id=RUN_ID) == expected


def test_load_names_an_escaping_path_as_a_path_error() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"})
    with _client(transport) as client:
        with pytest.raises(DatasetPathError):
            MlflowDatasetLoader(client).load(
                "../../../9/other/artifacts/qa.jsonl", run_id=RUN_ID
            )
    assert not transport.artifact_paths


def test_load_refuses_an_unknown_suffix() -> None:
    transport = FakeMlflow(artifacts={"qa.parquet": b"PAR1"})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="cannot infer a format"):
            MlflowDatasetLoader(client).load("qa.parquet", run_id=RUN_ID)
    assert not transport.artifact_paths


def test_loader_reports_a_missing_artifact() -> None:
    transport = FakeMlflow(artifacts={})
    with _client(transport) as client:
        with pytest.raises(DatasetArtifactNotFoundError, match="no artifact"):
            MlflowDatasetLoader(client).load_jsonl("absent.jsonl", run_id=RUN_ID)


def test_loader_reports_non_utf8_content() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b"\xff\xfe\x00"})
    with _client(transport) as client:
        with pytest.raises(DatasetFormatError, match="not UTF-8"):
            MlflowDatasetLoader(client).load_jsonl("qa.jsonl", run_id=RUN_ID)


# ---------------------------------------------------------------------------
# Contract: no new required dependencies, and the exported error surface
# ---------------------------------------------------------------------------


def test_importing_the_dataset_module_does_not_import_pandas() -> None:
    """pandas stays optional: an adapter that only reads JSONL never loads it.

    Checked in a fresh interpreter, because another test in this file imports
    pandas on purpose and a process-wide assertion would depend on ordering.
    """
    code = (
        "import sys, evalhub.adapter.dataset;"
        "assert 'pandas' not in sys.modules, 'pandas imported eagerly'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_every_loader_error_is_a_dataset_error() -> None:
    for error in (
        DatasetRunNotFoundError,
        DatasetArtifactNotFoundError,
        DatasetFormatError,
        DatasetOptionalDependencyError,
    ):
        assert issubclass(error, DatasetError)


def test_dataset_ref_encodes_the_reference_rules() -> None:
    assert DatasetRef("datasets/qa.jsonl", run_id=RUN_ID).run_id == RUN_ID
    assert (
        DatasetRef("datasets/qa.jsonl", experiment_name="exp", run_name="run").run_name
        == "run"
    )
    with pytest.raises(ValueError, match="artifact_path"):
        DatasetRef("")
    with pytest.raises(ValueError, match="run_id"):
        DatasetRef("datasets/qa.jsonl", experiment_name="exp")


def test_loader_resolves_the_run_a_dataset_ref_names() -> None:
    transport = FakeMlflow(artifacts={"datasets/qa.jsonl": b"{}"})
    ref = DatasetRef(
        "datasets/qa.jsonl",
        experiment_name="my-custom-datasets",
        run_name="qa-pairs-v3",
    )
    with _client(transport) as client:
        run = MlflowDatasetLoader(client).resolve_ref(ref)
    assert run.run_id == RUN_ID
    # Resolution goes through the same name search the keyword form uses.
    assert transport.search_bodies[0]["filter"] == (
        "attributes.run_name = 'qa-pairs-v3'"
    )


def test_loader_loads_a_dataset_ref() -> None:
    transport = FakeMlflow(artifacts={"datasets/qa.jsonl": b'{"q": "a"}\n'})
    ref = DatasetRef(
        "datasets/qa.jsonl",
        experiment_name="my-custom-datasets",
        run_name="qa-pairs-v3",
    )
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).load_ref(ref) == [{"q": "a"}]


def test_loader_downloads_the_bytes_a_dataset_ref_names() -> None:
    transport = FakeMlflow(artifacts={"datasets/qa.jsonl": b'{"q": "a"}\n'})
    ref = DatasetRef("datasets/qa.jsonl", run_id=RUN_ID)
    with _client(transport) as client:
        assert MlflowDatasetLoader(client).download_ref(ref) == b'{"q": "a"}\n'


def test_loader_streams_a_dataset_ref_to_a_file(tmp_path: Path) -> None:
    transport = FakeMlflow(artifacts={"datasets/qa.jsonl": b'{"q": "a"}\n'})
    ref = DatasetRef("datasets/qa.jsonl", run_id=RUN_ID)
    destination = tmp_path / "staged" / "qa.jsonl"
    with _client(transport) as client:
        written = MlflowDatasetLoader(client).download_to_ref(ref, destination)
    assert written.read_bytes() == b'{"q": "a"}\n'


# ---------------------------------------------------------------------------
# Boundary: an artifact path is confined to the run it names
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "attempt",
    [
        "../../../9/other-run/artifacts/results/score.json",
        "datasets/../../../../other-run/artifacts/results/score.json",
        "..",
        "datasets/..",
        "datasets\\other.jsonl",
        "%2e%2e/%2e%2e/%2e%2e/9/other/artifacts/x.jsonl",
        "..%2f..%2f..%2f9/other/artifacts/x.jsonl",
        "%2E%2E/%2E%2E/9/other/artifacts/x.jsonl",
        "",
        "   ",
    ],
)
def test_artifact_path_cannot_leave_the_run_root(attempt: str) -> None:
    """A traversal is refused before any request is made.

    The artifacts server resolves the path it is given against the artifact
    destination, so a ``..`` segment reaches another run's artifacts — and with
    an upload, overwrites them. Run ids are not secret: they appear in the
    dashboard, in job results, and in logs.
    """
    with pytest.raises(ValueError):
        validate_artifact_path(attempt)


@pytest.mark.parametrize(
    ("given", "expected"),
    [
        ("datasets/qa.jsonl", "datasets/qa.jsonl"),
        ("/datasets/qa.jsonl", "datasets/qa.jsonl"),
        ("datasets//qa.jsonl", "datasets/qa.jsonl"),
        ("./datasets/./qa.jsonl", "datasets/qa.jsonl"),
        ("qa.jsonl", "qa.jsonl"),
    ],
)
def test_artifact_path_normalisation_is_unchanged_for_safe_paths(
    given: str, expected: str
) -> None:
    assert validate_artifact_path(given) == expected


def test_download_refuses_a_traversal_without_touching_the_server() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"})
    with _client(transport) as client:
        with pytest.raises(ValueError, match="must not contain"):
            client.download_artifact(RUN_ID, "../../../9/other/artifacts/qa.jsonl")
    # Nothing was sent: get_run is not even called, so the attempt cannot be
    # used to probe whether a path exists.
    assert transport.requests == []


def test_upload_refuses_a_traversal_without_touching_the_server() -> None:
    transport = FakeMlflow(artifacts={})
    with _client(transport) as client:
        with pytest.raises(ValueError, match="must not contain"):
            client.upload_artifact(
                RUN_ID, "../../../9/other/artifacts/score.json", b"{}"
            )
    assert transport.requests == []


def test_loader_names_an_escaping_path_as_a_path_error() -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"})
    with _client(transport) as client:
        with pytest.raises(DatasetPathError, match="must not contain"):
            MlflowDatasetLoader(client).load_jsonl(
                "../../../9/other/artifacts/qa.jsonl", run_id=RUN_ID
            )
    assert transport.requests == []


# ---------------------------------------------------------------------------
# Streaming download to a file: the path for artifacts too big to parse
# ---------------------------------------------------------------------------


def _artifact(*, chunked: bool = False, **kwargs: Any) -> tuple[FakeMlflow, bytes]:
    payload = b'{"row": 1}\n' * 5000  # ~60 KiB, comfortably over one chunk
    transport = FakeMlflow(artifacts={"big.jsonl": payload}, chunked=chunked, **kwargs)
    return transport, payload


def test_download_to_file_matches_the_bytes_download(tmp_path: Path) -> None:
    transport, payload = _artifact()
    destination = tmp_path / "out" / "big.jsonl"
    with _client(transport) as client:
        returned = client.download_artifact_to_file(RUN_ID, "big.jsonl", destination)
    assert returned == destination
    assert destination.read_bytes() == payload


def test_download_to_file_streams_in_chunks(tmp_path: Path) -> None:
    """The body is consumed as an iterator, not assembled by the client."""
    transport, payload = _artifact(chunked=True)
    destination = tmp_path / "big.jsonl"
    with _client(transport) as client:
        client.download_artifact_to_file(RUN_ID, "big.jsonl", destination)
    assert destination.read_bytes() == payload


def test_download_to_file_leaves_no_partial_on_failure(tmp_path: Path) -> None:
    """A truncated artifact must not look like a usable one."""
    transport, _ = _artifact(fail_midway=True)
    destination = tmp_path / "big.jsonl"
    with _client(transport) as client:
        with pytest.raises(Exception):
            client.download_artifact_to_file(RUN_ID, "big.jsonl", destination)
    assert not destination.exists()
    assert list(tmp_path.glob(".*.part")) == []


def test_download_to_file_refuses_to_overwrite_by_default(tmp_path: Path) -> None:
    transport, payload = _artifact()
    destination = tmp_path / "big.jsonl"
    destination.write_bytes(b"previous content")
    with _client(transport) as client:
        with pytest.raises(FileExistsError, match="overwrite=True"):
            client.download_artifact_to_file(RUN_ID, "big.jsonl", destination)
        client.download_artifact_to_file(
            RUN_ID, "big.jsonl", destination, overwrite=True
        )
    assert destination.read_bytes() == payload
    # The refusal must not have consumed the network at all.
    assert transport.artifact_paths == [
        "/api/2.0/mlflow-artifacts/artifacts/workspaces/ws/7/run-1/artifacts/big.jsonl"
    ]


def test_download_to_file_checks_content_length_against_max_bytes(
    tmp_path: Path,
) -> None:
    transport, payload = _artifact()
    destination = tmp_path / "big.jsonl"
    with _client(transport) as client:
        with pytest.raises(ValueError, match="over the"):
            client.download_artifact_to_file(
                RUN_ID, "big.jsonl", destination, max_bytes=len(payload) - 1
            )
    assert not destination.exists()


def test_download_to_file_enforces_max_bytes_without_a_content_length(
    tmp_path: Path,
) -> None:
    """A server that sends no length is still bounded while streaming."""
    transport, payload = _artifact(omit_content_length=True)
    destination = tmp_path / "big.jsonl"
    with _client(transport) as client:
        with pytest.raises(ValueError, match="exceeded the max_bytes"):
            client.download_artifact_to_file(
                RUN_ID, "big.jsonl", destination, max_bytes=len(payload) - 1
            )
    assert not destination.exists()


def test_download_to_file_does_not_clobber_a_file_created_mid_transfer(
    tmp_path: Path,
) -> None:
    """The existence check runs before the transfer, so publication must re-check.

    A hard link is the atomic create-if-absent step; os.replace would have
    silently dropped the file the other writer created while this download was
    running, which is exactly what overwrite=False promises not to do.
    """
    transport = FakeMlflow(artifacts={"qa.jsonl": b"downloaded"})
    destination = tmp_path / "qa.jsonl"

    def create_concurrently() -> None:
        destination.write_bytes(b"concurrent")

    transport.on_artifact_get = create_concurrently
    with _client(transport) as client:
        with pytest.raises(FileExistsError, match="overwrite=True"):
            client.download_artifact_to_file(RUN_ID, "qa.jsonl", destination)
    assert destination.read_bytes() == b"concurrent"
    assert list(tmp_path.glob(".*.part")) == []


def test_download_to_file_refuses_a_traversal(tmp_path: Path) -> None:
    transport, _ = _artifact()
    with _client(transport) as client:
        with pytest.raises(ValueError, match="must not contain"):
            client.download_artifact_to_file(
                RUN_ID, "../../../9/other/artifacts/x.jsonl", tmp_path / "x.jsonl"
            )
    assert transport.requests == []


def test_loader_download_to_parses_nothing(tmp_path: Path) -> None:
    """The plain download keeps run resolution and skips the deserialiser."""
    transport = FakeMlflow(artifacts={"qa.jsonl": b'{"q": "a"}\n'})
    destination = tmp_path / "staged" / "qa.jsonl"
    with _client(transport) as client:
        written = MlflowDatasetLoader(client).download_to(
            "datasets/qa.jsonl",
            destination,
            experiment_name="my-custom-datasets",
            run_name="qa-pairs-v3",
        )
    assert written.read_bytes() == b'{"q": "a"}\n'
    # Resolution still happened (experiment + name), so the caller needs no run id.
    assert any("/runs/search" in path for _, path, _ in transport.requests)


def test_loader_download_to_reports_a_missing_artifact(tmp_path: Path) -> None:
    transport = FakeMlflow(artifacts={})
    with _client(transport) as client:
        with pytest.raises(DatasetArtifactNotFoundError):
            MlflowDatasetLoader(client).download_to(
                "absent.jsonl", tmp_path / "x.jsonl", run_id=RUN_ID
            )


def test_loader_download_to_reports_a_missing_artifact_behind_the_listing(
    tmp_path: Path,
) -> None:
    """A listing that still shows the file must not leak a raw API error.

    While a run is being written the listing and the GET can disagree; the
    buffered download maps that 404 to DatasetArtifactNotFoundError, and a caller
    catching DatasetError has to get the same answer from the streaming path.
    """
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"}, artifact_status=404)
    destination = tmp_path / "qa.jsonl"
    with _client(transport) as client:
        with pytest.raises(DatasetArtifactNotFoundError, match="no artifact"):
            MlflowDatasetLoader(client).download_to(
                "qa.jsonl", destination, run_id=RUN_ID
            )
    assert not destination.exists()
    assert list(tmp_path.glob(".*.part")) == []


def test_loader_download_to_names_an_escaping_path(tmp_path: Path) -> None:
    transport = FakeMlflow(artifacts={"qa.jsonl": b"{}"})
    with _client(transport) as client:
        with pytest.raises(DatasetPathError):
            MlflowDatasetLoader(client).download_to(
                "../../../9/x/artifacts/qa.jsonl", tmp_path / "x.jsonl", run_id=RUN_ID
            )
