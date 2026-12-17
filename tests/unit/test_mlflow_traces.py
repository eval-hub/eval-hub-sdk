"""MLflow trace search, parsing, and materialization via TracesNamespace."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from evalhub.adapter.mlflow import (
    MLflowAPIError,
    MlflowClient,
    TracesNamespace,
    _parse_trace,
)

pytestmark = pytest.mark.unit

# -- TracesNamespace.is_source_configured -----------------------------------


def test_configured_with_experiment_id() -> None:
    assert TracesNamespace.is_source_configured({"mlflow_traces_experiment_id": "42"})


def test_configured_with_experiment_name() -> None:
    assert TracesNamespace.is_source_configured(
        {"mlflow_traces_experiment_name": "my-exp"}
    )


def test_not_configured_empty() -> None:
    assert not TracesNamespace.is_source_configured({})


def test_not_configured_none() -> None:
    assert not TracesNamespace.is_source_configured(None)


def test_not_configured_blank_values() -> None:
    assert not TracesNamespace.is_source_configured(
        {"mlflow_traces_experiment_id": "", "mlflow_traces_experiment_name": "  "}
    )


# -- _parse_trace -----------------------------------------------------------


def test_parse_trace_basic() -> None:
    raw = {
        "info": {
            "request_id": "tr-abc123",
            "experiment_id": "1",
            "timestamp_ms": 1700000000000,
            "execution_time_ms": 500,
            "status": "OK",
            "tags": [
                {"key": "framework", "value": "langgraph"},
            ],
            "request_metadata": [
                {"key": "source", "value": "test"},
            ],
        },
        "data": {"spans": [{"name": "root"}]},
    }
    trace = _parse_trace(raw)
    assert trace.info.request_id == "tr-abc123"
    assert trace.info.experiment_id == "1"
    assert trace.info.status == "OK"
    assert trace.info.tags == {"framework": "langgraph"}
    assert trace.info.request_metadata == {"source": "test"}
    spans = trace.data["spans"]
    assert len(spans) == 1
    assert spans[0]["name"] == "root"
    assert spans[0]["span_type"] == "UNKNOWN"
    assert spans[0]["inputs"] == {}
    assert spans[0]["outputs"] == {}
    assert spans[0]["attributes"] == {}


def test_parse_trace_missing_fields() -> None:
    trace = _parse_trace({})
    assert trace.info.request_id == ""
    assert trace.info.tags == {}
    assert trace.data == {}


def test_parse_trace_flat_search_response() -> None:
    """Trace search returns trace fields at the top level, not wrapped in ``info``."""
    raw = {
        "request_id": "tr-abc123",
        "experiment_id": "1",
        "timestamp_ms": 1700000000000,
        "execution_time_ms": 45,
        "status": "OK",
        "tags": [{"key": "framework", "value": "langgraph"}],
        "request_metadata": [{"key": "source", "value": "test"}],
    }
    trace = _parse_trace(raw)
    assert trace.info.request_id == "tr-abc123"
    assert trace.info.experiment_id == "1"
    assert trace.info.status == "OK"
    assert trace.info.tags == {"framework": "langgraph"}
    assert trace.info.request_metadata == {"source": "test"}


def test_parse_trace_info_endpoint_response() -> None:
    raw = {
        "trace_info": {
            "request_id": "tr-xyz",
            "experiment_id": "2",
            "timestamp_ms": 100,
            "execution_time_ms": 10,
            "status": "OK",
            "tags": [],
            "request_metadata": [],
        }
    }
    trace = _parse_trace(raw)
    assert trace.info.request_id == "tr-xyz"
    assert trace.info.experiment_id == "2"


def test_artifact_server_path_odh_workspace() -> None:
    uri = "mlflow-artifacts:/workspaces/ws/1/run-abc/artifacts"
    path = MlflowClient._artifact_server_path(uri, "results/out.json")
    assert (
        path
        == "/api/2.0/mlflow-artifacts/artifacts/workspaces/ws/1/run-abc/artifacts/results/out.json"
    )


def test_artifact_server_path_upstream_run_ids_with_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLFLOW_WORKSPACE", "default")
    uri = "/private/tmp/mlflow/artifacts/6/run-abc/artifacts"
    path = MlflowClient._artifact_server_path(
        uri, "results/out.json", experiment_id="6", run_id="run-abc"
    )
    assert path == (
        "/api/2.0/mlflow-artifacts/artifacts/workspaces/default/6/run-abc/artifacts/results/out.json"
    )


def test_artifact_server_path_upstream_run_ids_no_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MLFLOW_WORKSPACE", raising=False)
    uri = "/private/tmp/mlflow/artifacts/6/run-abc/artifacts"
    path = MlflowClient._artifact_server_path(
        uri, "results/out.json", experiment_id="6", run_id="run-abc"
    )
    assert path == (
        "/api/2.0/mlflow-artifacts/artifacts/6/run-abc/artifacts/results/out.json"
    )


def test_artifact_server_path_http_proxied() -> None:
    uri = "http://localhost:5000/api/2.0/mlflow-artifacts/artifacts/1/run-abc/artifacts"
    path = MlflowClient._artifact_server_path(uri, "out.json")
    assert path == "/api/2.0/mlflow-artifacts/artifacts/1/run-abc/artifacts/out.json"


# -- TracesNamespace.search (mocked HTTP) -----------------------------------


def test_search_traces_parses_flat_search_response() -> None:
    mock_response = {
        "traces": [
            {
                "request_id": "tr-001",
                "experiment_id": "5",
                "timestamp_ms": 1700000000000,
                "execution_time_ms": 200,
                "status": "OK",
                "tags": [],
                "request_metadata": [],
            },
        ],
        "next_page_token": None,
    }
    mock_client = MagicMock(spec=MlflowClient)
    mock_client._get = MagicMock(return_value=mock_response)
    ns = TracesNamespace(mock_client)

    traces, token = ns.search(experiment_ids=["5"], max_results=10)
    assert len(traces) == 1
    assert traces[0].info.request_id == "tr-001"
    assert token is None


def test_search_traces_parses_response() -> None:
    mock_response = {
        "traces": [
            {
                "info": {
                    "request_id": "tr-001",
                    "experiment_id": "5",
                    "timestamp_ms": 1700000000000,
                    "execution_time_ms": 200,
                    "status": "OK",
                    "tags": [],
                    "request_metadata": [],
                },
                "data": {},
            },
            {
                "info": {
                    "request_id": "tr-002",
                    "experiment_id": "5",
                    "timestamp_ms": 1700000001000,
                    "execution_time_ms": 150,
                    "status": "ERROR",
                    "tags": [{"key": "k", "value": "v"}],
                    "request_metadata": [],
                },
                "data": {"spans": []},
            },
        ],
        "next_page_token": "tok123",
    }
    mock_client = MagicMock(spec=MlflowClient)
    mock_client._get = MagicMock(return_value=mock_response)
    ns = TracesNamespace(mock_client)

    traces, token = ns.search(experiment_ids=["5"], max_results=10)
    assert len(traces) == 2
    assert traces[0].info.request_id == "tr-001"
    assert traces[1].info.status == "ERROR"
    assert traces[1].info.tags == {"k": "v"}
    assert token == "tok123"


def test_search_traces_no_results() -> None:
    mock_client = MagicMock(spec=MlflowClient)
    mock_client._get = MagicMock(return_value={"traces": []})
    ns = TracesNamespace(mock_client)

    traces, token = ns.search(experiment_ids=["1"])
    assert traces == []
    assert token is None


# -- TracesNamespace.get ----------------------------------------------------


@pytest.mark.parametrize(
    ("status", "code", "message", "expect_guidance"),
    [
        (500, "INTERNAL_ERROR", "Trace data not stored in tracking store", True),
        (500, "INTERNAL_ERROR", "Database is unavailable", False),
        (404, "INTERNAL_ERROR", "Trace data not stored in tracking store", False),
        (500, "UNKNOWN", "Trace data not stored in tracking store", False),
        (
            500,
            "INTERNAL_ERROR",
            "Trace data not stored in tracking store: other error",
            False,
        ),
    ],
)
def test_get_trace_preserves_errors_and_explains_missing_v3_data(
    status: int, code: str, message: str, expect_guidance: bool
) -> None:
    response = httpx.Response(status, json={"error_code": code, "message": message})

    with MlflowClient(tracking_uri="https://mlflow.example.test") as client:
        with patch.object(client._client, "get", return_value=response) as get:
            with pytest.raises(MLflowAPIError) as caught:
                client.traces.get("tr-legacy")

    get.assert_called_once_with(
        "https://mlflow.example.test/api/3.0/mlflow/traces/get",
        params={"trace_id": "tr-legacy"},
    )
    assert caught.value.status_code == status
    assert caught.value.error_code == code
    raw_error = f"[{code}] {message} (HTTP {status})"
    if expect_guidance:
        assert "v3 trace store" in str(caught.value)
        assert "traces.create()" in str(caught.value)
        assert str(caught.value.__cause__) == raw_error
    else:
        assert str(caught.value) == raw_error
        assert caught.value.__cause__ is None


# -- TracesNamespace.materialize --------------------------------------------


def test_materialize_writes_files(tmp_path: Path) -> None:
    mock_client = MagicMock(spec=MlflowClient)
    mock_client.get_experiment_by_name.return_value = MagicMock(experiment_id="10")
    ns = TracesNamespace(mock_client)
    mock_client._get = MagicMock(
        return_value={
            "traces": [
                {
                    "info": {
                        "request_id": "abc",
                        "experiment_id": "10",
                        "timestamp_ms": 1700000000000,
                        "execution_time_ms": 300,
                        "status": "OK",
                        "tags": [],
                        "request_metadata": [],
                    },
                    "data": {"spans": [{"name": "root"}]},
                },
                {
                    "info": {
                        "request_id": "tr-def",
                        "experiment_id": "10",
                        "timestamp_ms": 0,
                        "execution_time_ms": 0,
                        "status": "ERROR",
                        "tags": [],
                        "request_metadata": [],
                    },
                    "data": {},
                },
            ],
            "next_page_token": None,
        }
    )

    _get_v3_responses = {
        "abc": {
            "info": {
                "request_id": "abc",
                "experiment_id": "10",
                "timestamp_ms": 1700000000000,
                "execution_time_ms": 300,
                "status": "OK",
                "tags": [],
                "request_metadata": [],
            },
            "data": {
                "spans": [
                    {
                        "name": "root",
                        "attributes": [
                            {
                                "key": "mlflow.spanType",
                                "value": {"string_value": "AGENT"},
                            },
                            {
                                "key": "mlflow.spanInputs",
                                "value": {
                                    "kvlist_value": {
                                        "values": [
                                            {
                                                "key": "q",
                                                "value": {"string_value": "hello"},
                                            }
                                        ]
                                    }
                                },
                            },
                            {
                                "key": "mlflow.spanOutputs",
                                "value": {
                                    "kvlist_value": {
                                        "values": [
                                            {
                                                "key": "a",
                                                "value": {"string_value": "world"},
                                            }
                                        ]
                                    }
                                },
                            },
                        ],
                    }
                ]
            },
        },
        "tr-def": {
            "info": {
                "request_id": "tr-def",
                "experiment_id": "10",
                "timestamp_ms": 0,
                "execution_time_ms": 0,
                "status": "ERROR",
                "tags": [],
                "request_metadata": [],
            },
            "data": {},
        },
    }
    mock_client._get_v3 = MagicMock(
        side_effect=lambda path, params: _get_v3_responses[params["trace_id"]]
    )

    out = ns.materialize(
        parameters={
            "mlflow_traces_experiment_name": "test-exp",
            "mlflow_traces_max_results": 10,
        },
        output_dir=tmp_path / "traces",
    )

    files = sorted(out.iterdir())
    assert len(files) == 2
    names = [f.name for f in files]
    assert "tr-abc.json" in names
    assert "tr-def.json" in names

    # Verify v3 endpoint path was used
    for call_args in mock_client._get_v3.call_args_list:
        assert call_args[0][0] == "/traces/get"

    content = json.loads((out / "tr-abc.json").read_text())
    assert content["info"]["request_id"] == "abc"
    spans = content["data"]["spans"]
    assert len(spans) == 1
    assert spans[0]["name"] == "root"
    assert spans[0]["span_type"] == "AGENT"
    assert spans[0]["inputs"] == {"q": "hello"}
    assert spans[0]["outputs"] == {"a": "world"}
    assert "mlflow.spanType" not in spans[0]["attributes"]


def test_materialize_resolves_experiment_name(tmp_path: Path) -> None:
    mock_client = MagicMock(spec=MlflowClient)
    mock_client.get_experiment_by_name.return_value = MagicMock(experiment_id="42")
    ns = TracesNamespace(mock_client)
    mock_client._get = MagicMock(
        return_value={
            "traces": [
                {
                    "info": {
                        "request_id": "x",
                        "experiment_id": "42",
                        "timestamp_ms": 0,
                        "execution_time_ms": 0,
                        "status": "OK",
                        "tags": [],
                        "request_metadata": [],
                    },
                    "data": {},
                },
            ],
            "next_page_token": None,
        }
    )
    mock_client._get_v3 = MagicMock(
        return_value={
            "info": {
                "request_id": "x",
                "experiment_id": "42",
                "timestamp_ms": 0,
                "execution_time_ms": 0,
                "status": "OK",
                "tags": [],
                "request_metadata": [],
            },
            "data": {},
        }
    )

    ns.materialize(
        parameters={"mlflow_traces_experiment_name": "my-exp"},
        output_dir=tmp_path,
    )
    mock_client.get_experiment_by_name.assert_called_once_with("my-exp")


def test_materialize_no_results_raises(tmp_path: Path) -> None:
    mock_client = MagicMock(spec=MlflowClient)
    mock_client._get = MagicMock(return_value={"traces": [], "next_page_token": None})
    ns = TracesNamespace(mock_client)

    with pytest.raises(ValueError, match="No traces returned"):
        ns.materialize(
            parameters={"mlflow_traces_experiment_id": "99"},
            output_dir=tmp_path,
        )
