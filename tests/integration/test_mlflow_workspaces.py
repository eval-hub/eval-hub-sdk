"""Workspace scoping against a real MLflow server with workspaces enabled.

Read the two halves together. The first tests show that a client naming one
workspace sees nothing of another: runs, searches, and artifacts are confined.
The last test shows *why that is not a tenancy guarantee* — the header is
supplied by the caller and nothing in MLflow authenticates it, so a client that
claims another workspace reads it. In the product the authority in front of
MLflow is `kubernetes-auth`, which turns the header into a SubjectAccessReview
against the job ServiceAccount's RBAC; that is a cluster test, not this one.

Keeping both halves means a future reader cannot cite the isolation tests as
evidence of cross-tenant protection.
"""

from __future__ import annotations

import uuid

import httpx
import pytest
from evalhub.adapter.dataset import DatasetError, MlflowDatasetLoader
from evalhub.adapter.mlflow import MLflowAPIError, MlflowClient

pytestmark = pytest.mark.integration

TENANT_A = "tenant-a"
TENANT_B = "tenant-b"
ARTIFACT = "datasets/secret.jsonl"
PAYLOAD = b'{"tenant": "a", "secret": true}\n'


def _client(uri: str, workspace: str | None) -> MlflowClient:
    headers = {"X-MLFLOW-WORKSPACE": workspace} if workspace else {}
    return MlflowClient(tracking_uri=uri, headers=headers)


@pytest.fixture(scope="module")
def workspaces(mlflow_server_with_workspaces: str) -> str:
    """Create two workspaces once, and return the server URL."""
    for name in (TENANT_A, TENANT_B):
        response = httpx.post(
            f"{mlflow_server_with_workspaces}/api/3.0/mlflow/workspaces",
            json={"name": name},
        )
        # 201 on creation; a repeated fixture setup may see the conflict.
        assert response.status_code in (200, 201, 409), response.text
    return mlflow_server_with_workspaces


@pytest.fixture
def tenant_a_data(workspaces: str) -> tuple[str, str, str]:
    """A run in tenant-a holding a dataset, plus the server URL."""
    uri = workspaces
    with _client(uri, TENANT_A) as client:
        experiment_id = client.get_or_create_experiment(
            f"datasets-{uuid.uuid4().hex[:8]}"
        )
        run = client.create_run(experiment_id, run_name="qa-pairs-v3")
        client.upload_artifact(run.run_id, ARTIFACT, PAYLOAD)
        return uri, experiment_id, run.run_id


def test_another_workspace_cannot_see_the_run(
    tenant_a_data: tuple[str, str, str],
) -> None:
    uri, _, run_id = tenant_a_data
    with _client(uri, TENANT_B) as other:
        with pytest.raises(MLflowAPIError) as excinfo:
            other.get_run(run_id)
    assert excinfo.value.status_code == 404


def test_another_workspace_cannot_search_the_run(
    tenant_a_data: tuple[str, str, str],
) -> None:
    uri, experiment_id, run_id = tenant_a_data
    with _client(uri, TENANT_B) as other:
        assert run_id not in {run.run_id for run in other.search_runs([experiment_id])}


def test_another_workspace_cannot_download_the_artifact(
    tenant_a_data: tuple[str, str, str],
) -> None:
    """The loader refuses at run resolution, before the artifact is addressed."""
    uri, _, run_id = tenant_a_data
    with _client(uri, TENANT_B) as other:
        with pytest.raises(DatasetError):
            MlflowDatasetLoader(other).load_jsonl(ARTIFACT, run_id=run_id)


def test_the_owning_workspace_reads_its_artifact(
    tenant_a_data: tuple[str, str, str],
) -> None:
    uri, _, run_id = tenant_a_data
    with _client(uri, TENANT_A) as owner:
        rows = MlflowDatasetLoader(owner).load_jsonl(ARTIFACT, run_id=run_id)
    assert rows == [{"tenant": "a", "secret": True}]


def test_the_server_refuses_an_artifact_path_naming_another_workspace(
    tenant_a_data: tuple[str, str, str],
) -> None:
    """Defence beyond the client: a path naming another workspace is rejected.

    This is the server-side counterpart of the client's ``..`` guard, and the
    reason the guard is not the only thing standing between two workspaces.
    """
    uri, experiment_id, run_id = tenant_a_data
    url = (
        f"{uri}/api/2.0/mlflow-artifacts/artifacts/workspaces/{TENANT_A}"
        f"/{experiment_id}/{run_id}/artifacts/{ARTIFACT}"
    )
    mismatched = httpx.get(url, headers={"X-MLFLOW-WORKSPACE": TENANT_B})
    assert mismatched.status_code == 400
    assert "targets workspace" in mismatched.text

    owner = httpx.get(url, headers={"X-MLFLOW-WORKSPACE": TENANT_A})
    assert owner.status_code == 200
    assert owner.content == PAYLOAD


def test_an_artifact_request_needs_a_workspace(
    tenant_a_data: tuple[str, str, str],
) -> None:
    """With workspaces on, an unheaded artifact request is refused, not defaulted."""
    uri, experiment_id, run_id = tenant_a_data
    url = (
        f"{uri}/api/2.0/mlflow-artifacts/artifacts/workspaces/{TENANT_A}"
        f"/{experiment_id}/{run_id}/artifacts/{ARTIFACT}"
    )
    response = httpx.get(url)
    assert response.status_code == 400


def test_workspace_isolation_is_scoping_not_authorisation(
    tenant_a_data: tuple[str, str, str],
) -> None:
    """The header is trusted: claiming a workspace reads it.

    This is expected of MLflow, which has no notion of a caller identity. It is
    asserted here so the tests above are never cited as evidence of cross-tenant
    protection: in a deployment that protection is the SubjectAccessReview that
    `kubernetes-auth` performs on this exact header, and only a cluster test can
    exercise it.
    """
    uri, _, run_id = tenant_a_data
    with _client(uri, TENANT_A) as claimant:
        assert claimant.download_artifact(run_id, ARTIFACT) == PAYLOAD
