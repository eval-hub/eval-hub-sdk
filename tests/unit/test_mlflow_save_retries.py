import json
from collections import Counter
from collections.abc import Callable

import httpx
import pytest
from evalhub.adapter.mlflow import Metric, MLflowAPIError, MlflowClient

pytestmark = pytest.mark.unit


@pytest.mark.parametrize("ambiguous_failure", [False, True])
def test_log_batch_retry_keeps_one_run(
    monkeypatch: pytest.MonkeyPatch, ambiguous_failure: bool
) -> None:
    monkeypatch.setattr("evalhub.adapter.mlflow.time.sleep", lambda _: None)
    attempts: Counter[str] = Counter()
    updates = []

    def respond(request: httpx.Request) -> httpx.Response:
        operation = request.url.path.rsplit("/", 1)[-1]
        attempts[operation] += 1
        if operation == "create":
            return httpx.Response(200, json={"run": {"info": {"run_id": "test-run"}}})
        body = json.loads(request.content)
        assert body["run_id"] == "test-run"
        if operation == "log-batch" and attempts[operation] == 1:
            error = httpx.ReadError if ambiguous_failure else httpx.ConnectError
            raise error("simulated failure", request=request)
        if operation == "update":
            updates.append(body["status"])
        return httpx.Response(200, json={})

    with MlflowClient(tracking_uri="http://mlflow.test") as client:
        client._client.close()
        client._client = httpx.Client(transport=httpx.MockTransport(respond))
        if ambiguous_failure:
            with pytest.raises(httpx.ReadError), client.start_run(
                "experiment"
            ) as run_id:
                client.log_batch(run_id, metrics=[Metric("accuracy", 1.0)])
        else:
            with client.start_run("experiment") as run_id:
                client.log_batch(run_id, metrics=[Metric("accuracy", 1.0)])

    assert attempts["create"] == 1
    assert attempts["log-batch"] == (1 if ambiguous_failure else 2)
    assert updates == (["FAILED"] if ambiguous_failure else ["FINISHED"])


@pytest.mark.parametrize("operation", ["create", "log-batch"])
@pytest.mark.parametrize("status_code", [502, 503, 504])
def test_ambiguous_gateway_failure_does_not_replay_write(
    monkeypatch: pytest.MonkeyPatch, operation: str, status_code: int
) -> None:
    attempts = []

    def respond(request: httpx.Request) -> httpx.Response:
        attempts.append(request.url.path)
        return httpx.Response(status_code, json={"message": "gateway failure"})

    with mock_tracking_client(monkeypatch, respond) as client:
        with pytest.raises(MLflowAPIError):
            if operation == "create":
                client.create_run("experiment")
            else:
                client.log_batch("run", metrics=[Metric("accuracy", 1.0)])

    assert len(attempts) == 1
    assert attempts[0].endswith(f"/runs/{operation}")


@pytest.mark.parametrize("operation", ["get-by-name", "update"])
@pytest.mark.parametrize("exhaust_retries", [False, True])
def test_replay_safe_operation_retries_http_503(
    monkeypatch: pytest.MonkeyPatch, operation: str, exhaust_retries: bool
) -> None:
    attempts = []

    def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path.endswith(f"/{operation}")
        attempts.append(request)
        if exhaust_retries or len(attempts) == 1:
            return httpx.Response(503, json={"message": "unavailable"})
        return httpx.Response(200, json={"experiment": {"experiment_id": "123"}})

    with mock_tracking_client(monkeypatch, respond) as client:
        if operation == "get-by-name":

            def call() -> None:
                experiment = client.get_experiment_by_name("experiment")
                assert experiment is not None
                assert experiment.experiment_id == "123"
        else:

            def call() -> None:
                client.update_run("run", status="FINISHED")

        if exhaust_retries:
            with pytest.raises(MLflowAPIError):
                call()
        else:
            call()

    assert len(attempts) == (3 if exhaust_retries else 2)


def mock_tracking_client(
    monkeypatch: pytest.MonkeyPatch,
    respond: Callable[[httpx.Request], httpx.Response],
) -> MlflowClient:
    monkeypatch.setattr("evalhub.adapter.mlflow.time.sleep", lambda _: None)
    client = MlflowClient(tracking_uri="http://mlflow.test")
    client._client.close()
    client._client = httpx.Client(transport=httpx.MockTransport(respond))
    return client
