import json
from collections import Counter

import httpx
import pytest
from evalhub.adapter.mlflow import Metric, MlflowClient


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
