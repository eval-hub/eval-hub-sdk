"""Dataset reads against a real MLflow server.

The unit tests assert the requests the SDK emits; they cannot tell you whether
MLflow serves those endpoints, applies the same artifact-path rules, or accepts
the run-name filter syntax. This module answers that by talking to a live
server, and is skipped when ``MLFLOW_TRACKING_URI`` is unset so a plain
``pytest -m unit`` run never needs one.

The server comes from the ``mlflow_server`` fixture in ``tests/conftest.py``: an
isolated MLflow on a free localhost port, with a temporary SQLite backend and
artifact directory, started with the MLflow version the dev dependencies pin.
Nothing here talks to a pre-existing service, so the CI job is a plain
``pytest -m integration``.

Run it with::

    uv run pytest -m integration
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import pytest
from evalhub.adapter.dataset import (
    DatasetArtifactNotFoundError,
    DatasetPathError,
    DatasetRunNotFoundError,
    MlflowDatasetLoader,
)
from evalhub.adapter.mlflow import MlflowClient

pytestmark = pytest.mark.integration

JSONL_ROWS = [
    {"question": "what is 2+2?", "answer": "4"},
    {"question": "what is 3+3?", "answer": "6"},
]
ARTIFACT = "datasets/qa_pairs.jsonl"


@dataclass(frozen=True)
class DatasetRun:
    """A live run holding a dataset, with the names a provider would be given."""

    run_id: str
    experiment_id: str
    experiment_name: str


@pytest.fixture
def client(
    mlflow_server: str, monkeypatch: pytest.MonkeyPatch
) -> Iterator[MlflowClient]:
    """A client for the fixture's server, with no inherited deployment settings.

    ``_start_mlflow`` removes every MLFLOW_* variable from the server's
    environment, so one left in this process would test a pair that cannot exist
    together: MLFLOW_WORKSPACE adds an ``X-MLFLOW-WORKSPACE`` header and a
    ``workspaces/{name}/`` path segment to every request, and the
    workspace-disabled server rejects both, so dataset setup fails for anyone who
    has it exported. The workspace tests build their own client and pass the
    header explicitly, so they keep testing what they mean to.
    """
    for name in [key for key in os.environ if key.startswith("MLFLOW_")]:
        monkeypatch.delenv(name, raising=False)
    with MlflowClient(tracking_uri=mlflow_server) as mlflow:
        yield mlflow


@pytest.fixture
def dataset_run(client: MlflowClient) -> DatasetRun:
    """Create a run, upload the JSONL dataset through the SDK, finish it."""
    experiment_name = f"datasets-{uuid.uuid4().hex[:8]}"
    experiment_id = client.get_or_create_experiment(experiment_name)
    run = client.create_run(experiment_id, run_name="qa-pairs-v3")
    body = "".join(json.dumps(row) + "\n" for row in JSONL_ROWS).encode()
    client.upload_artifact(run.run_id, ARTIFACT, body, "application/x-ndjson")
    client.update_run(run.run_id, status="FINISHED")
    return DatasetRun(
        run_id=run.run_id,
        experiment_id=experiment_id,
        experiment_name=experiment_name,
    )


def test_upload_then_download_round_trips(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    content = client.download_artifact(dataset_run.run_id, ARTIFACT)
    expected = "".join(json.dumps(row) + "\n" for row in JSONL_ROWS).encode()
    assert content == expected


def test_list_artifacts_sees_what_was_uploaded(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    listed = client.list_artifacts(dataset_run.run_id, "datasets")
    assert [entry.path for entry in listed] == [ARTIFACT]


def test_search_runs_returns_the_run_with_its_metadata(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    runs = client.search_runs([dataset_run.experiment_id])
    assert dataset_run.run_id in {run.run_id for run in runs}
    # RunInfo from a search carries the fields the loader needs next: the id to
    # download with, and an artifact root to resolve the path from.
    found = next(run for run in runs if run.run_id == dataset_run.run_id)
    assert found.experiment_id == dataset_run.experiment_id
    assert found.run_name == "qa-pairs-v3"
    assert found.artifact_uri


def test_search_runs_filters_on_attributes(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    finished = client.search_runs(
        [dataset_run.experiment_id],
        filter_string="attributes.status = 'FINISHED'",
    )
    assert dataset_run.run_id in {run.run_id for run in finished}

    running = client.search_runs(
        [dataset_run.experiment_id],
        filter_string="attributes.status = 'RUNNING'",
    )
    assert dataset_run.run_id not in {run.run_id for run in running}


def test_loader_resolves_by_run_id(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    rows = MlflowDatasetLoader(client).load_jsonl(ARTIFACT, run_id=dataset_run.run_id)
    assert rows == JSONL_ROWS


def test_loader_resolves_by_experiment_and_run_name(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    """The name-based path depends on search, so this is its end-to-end proof."""
    rows = MlflowDatasetLoader(client).load_jsonl(
        ARTIFACT,
        experiment_name=dataset_run.experiment_name,
        run_name="qa-pairs-v3",
    )
    assert rows == JSONL_ROWS


def test_loader_resolves_a_run_name_with_an_apostrophe(
    client: MlflowClient,
) -> None:
    """A quoted run name has to be delimited, not escaped.

    MLflow strips the filter's quotes and does not unescape the value, so the
    backslash-escaped form would search for a name containing a backslash and
    report this run as missing. This is the assertion the fake transport cannot
    make: it checks the filter text, not what MLflow's parser does with it.
    """
    experiment_name = f"datasets-{uuid.uuid4().hex[:8]}"
    experiment_id = client.get_or_create_experiment(experiment_name)
    run = client.create_run(experiment_id, run_name="Bob's dataset")
    body = "".join(json.dumps(row) + "\n" for row in JSONL_ROWS).encode()
    client.upload_artifact(run.run_id, ARTIFACT, body, "application/x-ndjson")
    client.update_run(run.run_id, status="FINISHED")

    rows = MlflowDatasetLoader(client).load_jsonl(
        ARTIFACT, experiment_name=experiment_name, run_name="Bob's dataset"
    )
    assert rows == JSONL_ROWS


def test_loader_reports_a_missing_artifact(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    with pytest.raises(DatasetArtifactNotFoundError):
        MlflowDatasetLoader(client).load_jsonl(
            "datasets/absent.jsonl", run_id=dataset_run.run_id
        )


def test_loader_reports_a_missing_run(client: MlflowClient) -> None:
    with pytest.raises(DatasetRunNotFoundError):
        MlflowDatasetLoader(client).resolve_run(run_id="0" * 32)


def test_loader_reports_a_missing_experiment_name(client: MlflowClient) -> None:
    with pytest.raises(DatasetRunNotFoundError):
        MlflowDatasetLoader(client).resolve_run(
            experiment_name=f"absent-{uuid.uuid4().hex[:8]}", run_name="qa-pairs-v3"
        )


def test_a_path_cannot_reach_another_runs_artifacts(
    client: MlflowClient, dataset_run: DatasetRun
) -> None:
    """The regression guard for cross-run reads, against a real artifacts server.

    MLflow resolves the path it is handed against the artifact destination, so
    before the guard a relative ``..`` walked out of the run root and returned a
    different run's file. This asserts the server would have obliged and the SDK
    now refuses first, so the test stays meaningful if the client's guard is
    removed.
    """
    # The traversal climbs out of this run and back in by absolute position,
    # which is the shape that reached a sibling run's file.
    escape = (
        f"../../../{dataset_run.experiment_id}/{dataset_run.run_id}"
        f"/artifacts/{ARTIFACT}"
    )
    with pytest.raises(DatasetPathError):
        MlflowDatasetLoader(client).load_jsonl(escape, run_id=dataset_run.run_id)
    with pytest.raises(ValueError):
        client.download_artifact(dataset_run.run_id, escape)


def test_download_to_file_streams_a_dataset_to_disk(
    client: MlflowClient, dataset_run: DatasetRun, tmp_path: Path
) -> None:
    """The large-artifact path: bytes land on disk, nothing is parsed."""
    destination = tmp_path / "staged" / "qa_pairs.jsonl"
    written = MlflowDatasetLoader(client).download_to(
        ARTIFACT, destination, run_id=dataset_run.run_id
    )
    assert written == destination
    expected = "".join(json.dumps(row) + "\n" for row in JSONL_ROWS).encode()
    assert destination.read_bytes() == expected


def test_download_to_file_handles_an_artifact_bigger_than_one_chunk(
    client: MlflowClient, dataset_run: DatasetRun, tmp_path: Path
) -> None:
    """Several 64 KiB chunks through a real server, one file, exact bytes."""
    rows = [{"q": f"question {index:05d}", "a": "x" * 60} for index in range(5000)]
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    assert len(payload) > 65536 * 3
    client.upload_artifact(dataset_run.run_id, "datasets/large.jsonl", payload)

    destination = tmp_path / "large.jsonl"
    MlflowDatasetLoader(client).download_to(
        "datasets/large.jsonl", destination, run_id=dataset_run.run_id
    )
    assert destination.stat().st_size == len(payload)
    assert destination.read_bytes() == payload


def test_download_to_file_leaves_nothing_behind_for_a_missing_artifact(
    client: MlflowClient, dataset_run: DatasetRun, tmp_path: Path
) -> None:
    destination = tmp_path / "absent.jsonl"
    with pytest.raises(DatasetArtifactNotFoundError):
        MlflowDatasetLoader(client).download_to(
            "datasets/absent.jsonl", destination, run_id=dataset_run.run_id
        )
    assert not destination.exists()
    assert list(tmp_path.glob(".*.part")) == []
