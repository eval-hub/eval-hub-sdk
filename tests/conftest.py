"""Pytest configuration for eval-hub-sdk tests.

The MLflow fixture lives here rather than under ``tests/e2e`` because more than
one suite needs a real server: the E2E artifact tests and the integration
dataset tests. It stays a fixture instead of a CI service container so the same
``pytest`` invocation works locally, needs no orchestration in YAML, and cannot
drift from the MLflow version the dev dependencies pin.
"""

import importlib.util
import os
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Generator
from typing import Any

import httpx
import pytest

pytest_plugins = ["tests.fixtures.atif", "tests.fixtures.nemogym"]


def pytest_addoption(parser: Any) -> None:
    """Add custom command line options."""
    parser.addoption(
        "--e2e-debug",
        action="store_true",
        default=False,
        help="Enable DEBUG logging for E2E test fixtures",
    )


@pytest.fixture(scope="module")
def mlflow_server(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[str, None, None]:
    """Start an isolated MLflow artifact server using the test interpreter."""
    yield from _start_mlflow(tmp_path_factory, "mlflow-server")


@pytest.fixture(scope="module")
def mlflow_server_with_workspaces(
    tmp_path_factory: pytest.TempPathFactory,
) -> Generator[str, None, None]:
    """An isolated MLflow server with multi-workspace support enabled.

    Workspaces are namespacing, not authorisation: the header naming one is
    supplied by the caller, so this models what the product's MLflow does when
    kubernetes-auth is the authority in front of it. The tests using it assert
    scoping, and one of them asserts the absence of authorisation so that the
    others are not mistaken for tenancy guarantees.
    """
    yield from _start_mlflow(
        tmp_path_factory, "mlflow-server-workspaces", extra_args=["--enable-workspaces"]
    )


def _start_mlflow(
    tmp_path_factory: pytest.TempPathFactory,
    prefix: str,
    extra_args: list[str] | None = None,
) -> Generator[str, None, None]:
    """Start an isolated MLflow artifact server using the test interpreter."""
    if importlib.util.find_spec("mlflow") is None:
        pytest.skip("MLflow is not installed; run uv sync to install dev dependencies")

    server_dir = tmp_path_factory.mktemp(prefix)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base_url = f"http://127.0.0.1:{port}"
    # Do not inherit deployment credentials, workspace, or server configuration.
    server_env = {
        key: value for key, value in os.environ.items() if not key.startswith("MLFLOW_")
    }
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--workers",
        "1",
        "--backend-store-uri",
        f"sqlite:///{server_dir / 'mlflow.db'}",
        "--serve-artifacts",
        "--default-artifact-root",
        "mlflow-artifacts:/",
        "--artifacts-destination",
        str(server_dir / "artifacts"),
        *(extra_args or []),
    ]
    log_file = server_dir / "server.log"
    with log_file.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=server_dir,
            env=server_env,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=os.name != "nt",
        )
        try:
            deadline = time.monotonic() + 60
            with httpx.Client(timeout=1.0, trust_env=False) as health_client:
                while time.monotonic() < deadline:
                    if process.poll() is not None:
                        pytest.fail(
                            f"MLflow exited during startup:\n{log_file.read_text()}"
                        )
                    try:
                        if health_client.get(f"{base_url}/health").status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.2)
                else:
                    pytest.fail(f"MLflow startup timed out:\n{log_file.read_text()}")
            yield base_url
        finally:
            # The MLflow CLI launches a child server; stop the entire process tree.
            if os.name == "nt":
                subprocess.run(
                    ["taskkill", "/PID", str(process.pid), "/T", "/F"],
                    check=False,
                    timeout=10,
                )
            else:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                if os.name == "nt":
                    process.kill()
                else:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
