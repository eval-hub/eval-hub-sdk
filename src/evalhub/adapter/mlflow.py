"""Lightweight MLflow tracking client.

A minimal, zero-dependency (beyond httpx) client for the MLflow REST API.
Covers experiment and run lifecycle plus metric/param/tag logging — the
subset needed by the EvalHub adapter SDK.

Modelled after github.com/opendatahub-io/mlflow-go.
"""

from __future__ import annotations

import base64
import datetime
import io
import json
import logging
import mimetypes
import os
import re
import tempfile
import time
import uuid
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote, unquote

import httpx

logger = logging.getLogger(__name__)

# MLflow REST API base path
_API = "/api/2.0/mlflow"
# MLflow 3.x REST API base path (used for trace endpoints that include spans)
_API_V3 = "/api/3.0/mlflow"
# MLflow Artifacts server base path (separate from tracking API)
_ARTIFACTS_API = "/api/2.0/mlflow-artifacts/artifacts"
# Search runs answers at most this many rows per page; a bigger request is
# rejected rather than truncated, so the client pages and concatenates.
_SEARCH_PAGE_LIMIT = 1000
# Artifact download chunk size. Matches the upload read size so a large artifact
# costs the same bounded memory in either direction (64 KiB).
_DOWNLOAD_CHUNK_SIZE = 65536
# How much of an error response body to read, so a large error body cannot turn a
# failed download into a memory problem.
_ERROR_BODY_LIMIT = 8192


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------


@dataclass
class Metric:
    key: str
    value: float
    timestamp: int = 0  # unix ms; 0 = auto-fill
    step: int = 0


# Tracking REST /runs/log-batch rejects keys outside [A-Za-z0-9_\-.\s:/]
_BAD_MLFLOW_METRIC_KEY_CHARS = re.compile(r"[^a-zA-Z0-9_\-.\s:/]+")


def sanitize_metric_key_for_api(name: str) -> str:
    """Map metric names to MLflow-safe keys (e.g. lm-eval ``acc,none`` → ``acc_none``).

    Used only when logging to MLflow; ``JobResults`` metric names are unchanged.
    """
    s = _BAD_MLFLOW_METRIC_KEY_CHARS.sub("_", name).strip().strip("_")
    return s or "metric"


@dataclass
class Param:
    key: str
    value: str


@dataclass
class RunInfo:
    run_id: str
    experiment_id: str
    run_name: str = ""
    status: str = "RUNNING"
    start_time: int = 0
    end_time: int = 0
    artifact_uri: str = ""
    lifecycle_stage: str = ""


@dataclass
class Experiment:
    experiment_id: str
    name: str
    artifact_location: str = ""
    lifecycle_stage: str = ""
    tags: dict[str, str] = field(default_factory=dict)


@dataclass
class ArtifactInfo:
    path: str
    is_dir: bool = False
    file_size: int = 0


@dataclass
class MlflowArtifact:
    """An artifact to upload to MLflow alongside metrics."""

    path: str
    content: bytes
    content_type: str = "application/octet-stream"


@dataclass
class MlflowFileArtifact:
    """A local file saved at ``path`` relative to the run artifact root.

    The source must be complete, unchanged, and available until synchronous
    ``save()`` returns. The SDK does not own or delete the source file.
    ``content_type`` is inferred from the source extension when omitted (ODH
    only; the upstream API does not accept a MIME override).
    """

    path: str
    local_path: str | Path
    content_type: str | None = None


@dataclass
class SpanInfo:
    """A single span within an MLflow trace."""

    span_id: str
    name: str
    parent_span_id: str | None = None
    status: str = ""
    start_time_ns: int = 0
    end_time_ns: int = 0
    attributes: dict[str, Any] = field(default_factory=dict)
    events: list[dict[str, Any]] = field(default_factory=list)
    inputs: Any = None
    outputs: Any = None


@dataclass
class TraceInfo:
    """Metadata for an MLflow trace."""

    request_id: str
    experiment_id: str
    timestamp_ms: int = 0
    execution_time_ms: int = 0
    status: str = ""
    tags: dict[str, str] = field(default_factory=dict)
    request_metadata: dict[str, str] = field(default_factory=dict)


@dataclass
class Trace:
    """An MLflow trace (info + span data)."""

    info: TraceInfo
    data: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class MLflowAPIError(Exception):
    """Error returned by the MLflow REST API."""

    def __init__(self, status_code: int, error_code: str, message: str) -> None:
        self.status_code = status_code
        self.error_code = error_code
        self.message = message
        super().__init__(f"[{error_code}] {message} (HTTP {status_code})")


def _is_resource_already_exists(err: Exception) -> bool:
    return (
        isinstance(err, MLflowAPIError) and err.error_code == "RESOURCE_ALREADY_EXISTS"
    )


def _content_length(value: str | None) -> int | None:
    """Parse a Content-Length header, or None when absent or unusable."""
    if not value:
        return None
    try:
        length = int(value)
    except ValueError:
        return None
    return length if length >= 0 else None


def _write_chunks(sink: Any, chunks: Iterator[bytes]) -> None:
    """Collect a chunk iterator into a writable object."""
    for chunk in chunks:
        sink.write(chunk)


def _read_error_body(resp: httpx.Response) -> bytes:
    """Read at most ``_ERROR_BODY_LIMIT`` bytes of an error body.

    ``resp.read()`` materialises the whole body before anything can truncate
    it, so a proxy that answers a failed download with a large body would cost
    the pod that body's size — the opposite of what the limit is for. The
    stream is consumed only until the limit is reached; the rest is left
    unread and the response is closed by the caller's context manager.
    """
    buffer = bytearray()
    for chunk in resp.iter_bytes(_DOWNLOAD_CHUNK_SIZE):
        buffer.extend(chunk)
        if len(buffer) >= _ERROR_BODY_LIMIT:
            break
    return bytes(buffer[:_ERROR_BODY_LIMIT])


def _publish(partial: Path, target: Path, *, overwrite: bool) -> None:
    """Move a finished transfer into place, refusing to drop a concurrent file.

    ``os.replace`` silently replaces whatever is at ``target``, which the
    existence check at the start of a download cannot prevent: a transfer can run
    for minutes, and another downloader can create the file in the meantime. A
    hard link is the atomic create-if-absent step — it fails when the target
    exists and leaves that file untouched — so ``overwrite=False`` publishes with
    one. ``overwrite=True`` is a plain rename, which is what it asks for.
    """
    if overwrite:
        os.replace(partial, target)
        return
    try:
        os.link(partial, target)
    except FileExistsError:
        raise FileExistsError(
            f"{target} already exists; pass overwrite=True to replace it"
        ) from None
    partial.unlink()


def validate_artifact_path(artifact_path: str) -> str:
    """Normalise an artifact path relative to a run's artifact root.

    A ``..`` segment is refused rather than resolved. The artifacts server builds
    a filesystem/object-store path from this value and does not confine it to the
    run's own directory, so ``"../../../<other-experiment>/<other-run>/artifacts/x"``
    reads — and with an upload, overwrites — another run's artifacts. Run and
    experiment ids are not secrets (they appear in dashboards, job results, and
    logs), so that is a real cross-run boundary, not a theoretical one.

    Leading slashes are dropped because a caller means "relative to the run
    root" either way, and repeated slashes are collapsed so the same path has one
    spelling.
    """
    artifact_path = artifact_path.strip()
    if "\x00" in artifact_path:
        raise ValueError("artifact path must not contain a NUL byte")
    if "\\" in artifact_path:
        raise ValueError(
            f"artifact path must use '/' separators, got {artifact_path!r}"
        )
    segments: list[str] = []
    for segment in artifact_path.split("/"):
        if segment in ("", "."):
            continue
        if segment == "..":
            raise ValueError(
                "artifact path must not contain '..': "
                f"{artifact_path!r} would escape the run's artifact root"
            )
        segments.append(segment)
    if not segments:
        raise ValueError(f"artifact path is empty: {artifact_path!r}")
    resolved = "/".join(segments)
    # The path is about to be percent-encoded into a URL, and MLflow decodes it
    # again on arrival, so a caller could hand over "%2e%2e" that only becomes
    # ".." after decoding. Current servers reject that (HTTP 400), but a guard
    # that depends on the server's version is no guard.
    decoded = unquote(resolved)
    if decoded != resolved and any(segment == ".." for segment in decoded.split("/")):
        raise ValueError(
            "artifact path must not encode '..': "
            f"{artifact_path!r} would escape the run's artifact root"
        )
    return resolved


def _detect_ca_bundle() -> Path | None:
    """Auto-detect CA bundle from standard OpenShift / Kubernetes locations."""
    candidates = [
        Path("/etc/pki/ca-trust/source/anchors/service-ca.crt"),  # OpenShift
        Path(
            "/var/run/secrets/kubernetes.io/serviceaccount/service-ca.crt"
        ),  # OpenShift SA
        Path("/var/run/secrets/kubernetes.io/serviceaccount/ca.crt"),  # Kubernetes
    ]
    for path in candidates:
        if path.exists():
            logger.debug("Auto-detected CA bundle at: %s", path)
            return path
    return None


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class MlflowClient:
    """Minimal MLflow tracking client using the REST API.

    Configuration priority (mirrors the official SDK and mlflow-go):
    1. Explicit constructor arguments
    2. Environment variables (MLFLOW_TRACKING_URI, MLFLOW_TRACKING_TOKEN, etc.)

    Example::

        client = MlflowClient(tracking_uri="http://localhost:5000")

        exp_id = client.get_or_create_experiment("my-experiment")
        with client.start_run(exp_id, run_name="eval-42") as run_id:
            client.log_batch(
                run_id,
                metrics=[Metric("accuracy", 0.95)],
                params=[Param("model", "llama-3")],
                tags={"env": "ci"},
            )
    """

    def __init__(
        self,
        tracking_uri: str | None = None,
        token: str | None = None,
        token_path: str | Path | None = None,
        headers: dict[str, str] | None = None,
        insecure: bool | None = None,
        timeout: float = 30.0,
        ca_bundle: str | Path | None = None,
    ) -> None:
        # --- Tracking URI ---
        self._tracking_uri = (
            tracking_uri or os.environ.get("MLFLOW_TRACKING_URI") or ""
        ).rstrip("/")
        if not self._tracking_uri:
            raise ValueError(
                "MLflow tracking URI is required "
                "(pass tracking_uri or set MLFLOW_TRACKING_URI)"
            )

        # --- Auth token ---
        self._token = self._resolve_token(token, token_path)

        # --- HTTP headers ---
        req_headers: dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self._token:
            req_headers["Authorization"] = f"Bearer {self._token}"

        # Workspace header (Red Hat midstream multi-tenant MLflow fork)
        workspace = os.environ.get("MLFLOW_WORKSPACE")
        if workspace:
            req_headers["X-MLFLOW-WORKSPACE"] = workspace

        # Caller-supplied headers win (can override workspace / auth)
        if headers:
            req_headers.update(headers)

        # --- TLS verification ---
        # Priority:
        #   1. explicit insecure param
        #   2. MLFLOW_TRACKING_INSECURE_TLS / MLFLOW_INSECURE_SKIP_TLS_VERIFY env
        #   3. explicit ca_bundle param
        #   4. MLFLOW_TRACKING_SERVER_CERT_PATH env (what mlflow-skinny used)
        #   5. auto-detect from standard OpenShift / K8s locations
        #   6. system defaults
        if insecure is None:
            insecure = False
            for env_name in (
                "MLFLOW_TRACKING_INSECURE_TLS",
                "MLFLOW_INSECURE_SKIP_TLS_VERIFY",
            ):
                if os.environ.get(env_name, "").lower() in ("true", "1"):
                    insecure = True
                    break

        if insecure:
            verify: bool | str = False
        elif ca_bundle:
            verify = str(ca_bundle)
        else:
            # Check the env var that mlflow-skinny / the eval-hub service sets
            env_cert = os.environ.get("MLFLOW_TRACKING_SERVER_CERT_PATH")
            if env_cert and Path(env_cert).exists():
                verify = env_cert
            else:
                detected = _detect_ca_bundle()
                verify = str(detected) if detected else True

        self._client = httpx.Client(
            timeout=httpx.Timeout(timeout),
            verify=verify,
            headers=req_headers,
        )
        self._traces = TracesNamespace(self)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> MlflowClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- token resolution ---------------------------------------------------

    @staticmethod
    def _resolve_token(
        explicit: str | None,
        token_path: str | Path | None,
    ) -> str | None:
        if explicit:
            return explicit

        # MLFLOW_TRACKING_TOKEN takes precedence
        env_token = os.environ.get("MLFLOW_TRACKING_TOKEN")
        if env_token:
            return env_token

        # Then try the token-path env var (ROSA/STS projected token)
        path = token_path or os.environ.get("MLFLOW_TRACKING_TOKEN_PATH")
        if path:
            try:
                return Path(path).read_text().strip() or None
            except OSError as e:
                logger.warning("Could not read MLflow token from %s: %s", path, e)

        return None

    # -- low-level HTTP -----------------------------------------------------

    @staticmethod
    def _retry_tracking_request(
        request: Callable[[], httpx.Response], path: str, *, replay_safe: bool
    ) -> httpx.Response:
        # A connection failure occurs before an HTTP request is sent. A lost
        # response or gateway error can occur after MLflow committed a write.
        retryable_errors: tuple[type[httpx.TransportError], ...] = (
            httpx.ConnectError,
            httpx.ConnectTimeout,
            httpx.PoolTimeout,
        )
        if replay_safe:
            retryable_errors += (
                httpx.ReadError,
                httpx.ReadTimeout,
                httpx.WriteError,
                httpx.WriteTimeout,
                httpx.RemoteProtocolError,
            )

        for delay in (0.25, 0.5):
            try:
                response = request()
            except retryable_errors as exc:
                logger.warning("Retrying MLflow %s after %s", path, type(exc).__name__)
            else:
                if not replay_safe or response.status_code not in (502, 503, 504):
                    return response
                logger.warning(
                    "Retrying MLflow %s after HTTP %d", path, response.status_code
                )
                response.close()
            time.sleep(delay)
        return request()

    def _post(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._tracking_uri}{_API}{path}"
        if path in ("/runs/create", "/runs/log-batch", "/runs/update"):
            resp = self._retry_tracking_request(
                lambda: self._client.post(url, json=body),
                path,
                replay_safe=path == "/runs/update",
            )
        else:
            resp = self._client.post(url, json=body)
        return self._handle(resp)

    def _get(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        url = f"{self._tracking_uri}{_API}{path}"
        if path == "/experiments/get-by-name":
            resp = self._retry_tracking_request(
                lambda: self._client.get(url, params=params), path, replay_safe=True
            )
        else:
            resp = self._client.get(url, params=params)
        return self._handle(resp)

    def _get_v3(self, path: str, params: dict[str, str]) -> dict[str, Any]:
        url = f"{self._tracking_uri}{_API_V3}{path}"
        resp = self._client.get(url, params=params)
        return self._handle(resp)

    def _post_v3(self, path: str, body: dict[str, Any]) -> dict[str, Any]:
        url = f"{self._tracking_uri}{_API_V3}{path}"
        resp = self._client.post(url, json=body)
        return self._handle(resp)

    @staticmethod
    def _handle(resp: httpx.Response) -> dict[str, Any]:
        if not (200 <= resp.status_code < 300):
            try:
                body = resp.json()
            except Exception:
                body = {}
            raise MLflowAPIError(
                status_code=resp.status_code,
                error_code=body.get("error_code", "UNKNOWN"),
                message=body.get("message", resp.text),
            )
        if not resp.content:
            return {}
        return resp.json()  # type: ignore[no-any-return]

    # -- Experiment operations ----------------------------------------------

    def create_experiment(self, name: str) -> str:
        data = self._post("/experiments/create", {"name": name})
        return str(data["experiment_id"])

    def get_experiment_by_name(self, name: str) -> Experiment | None:
        try:
            data = self._get("/experiments/get-by-name", {"experiment_name": name})
        except MLflowAPIError as e:
            if e.error_code == "RESOURCE_DOES_NOT_EXIST":
                return None
            raise
        exp = data.get("experiment", {})
        return Experiment(
            experiment_id=exp.get("experiment_id", ""),
            name=exp.get("name", ""),
            artifact_location=exp.get("artifact_location", ""),
            lifecycle_stage=exp.get("lifecycle_stage", ""),
            tags=_kv_list_to_dict(exp.get("tags")),
        )

    def get_or_create_experiment(self, name: str) -> str:
        exp = self.get_experiment_by_name(name)
        if exp is not None:
            return exp.experiment_id
        try:
            return self.create_experiment(name)
        except MLflowAPIError as e:
            # Handle race condition: another process created it between
            # our check and our create call.
            if _is_resource_already_exists(e):
                exp = self.get_experiment_by_name(name)
                if exp is not None:
                    return exp.experiment_id
            raise

    # -- Run operations -----------------------------------------------------

    def create_run(
        self,
        experiment_id: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> RunInfo:
        body: dict[str, Any] = {
            "experiment_id": experiment_id,
            "start_time": _now_ms(),
        }
        if run_name:
            body["run_name"] = run_name
        if tags:
            body["tags"] = [{"key": k, "value": v} for k, v in tags.items()]

        data = self._post("/runs/create", body)
        return self._run_info(data.get("run", {}).get("info", {}))

    def update_run(
        self,
        run_id: str,
        status: str | None = None,
        end_time: int | None = None,
        run_name: str | None = None,
    ) -> None:
        body: dict[str, Any] = {"run_id": run_id}
        if status:
            body["status"] = status
        if end_time is not None:
            body["end_time"] = end_time
        if run_name:
            body["run_name"] = run_name
        self._post("/runs/update", body)

    @contextmanager
    def start_run(
        self,
        experiment_id: str,
        run_name: str | None = None,
        tags: dict[str, str] | None = None,
    ) -> Iterator[str]:
        """Context manager that creates a run and finalises it on exit.

        Yields the run_id.  On normal exit the run is marked FINISHED;
        on exception it is marked FAILED.
        """
        run_info = self.create_run(experiment_id, run_name=run_name, tags=tags)
        run_id = run_info.run_id
        # Keep the FINISHED and FAILED paths separate so that a transient
        # failure in the FINISHED update doesn't incorrectly mark the run
        # as FAILED (the work completed successfully in that case).
        failed = False
        try:
            yield run_id
        except BaseException:
            failed = True
            try:
                self.update_run(run_id, status="FAILED", end_time=_now_ms())
            except Exception:
                logger.warning("Could not mark run %s as FAILED", run_id)
            raise
        if not failed:
            self.update_run(run_id, status="FINISHED", end_time=_now_ms())

    # -- Logging operations -------------------------------------------------

    def log_batch(
        self,
        run_id: str,
        metrics: list[Metric] | None = None,
        params: list[Param] | None = None,
        tags: dict[str, str] | None = None,
    ) -> None:
        now = _now_ms()
        body: dict[str, Any] = {"run_id": run_id}

        if metrics:
            body["metrics"] = [
                {
                    "key": m.key,
                    "value": m.value,
                    "timestamp": m.timestamp or now,
                    "step": m.step,
                }
                for m in metrics
            ]

        if params:
            body["params"] = [{"key": p.key, "value": p.value} for p in params]

        if tags:
            body["tags"] = [{"key": k, "value": v} for k, v in tags.items()]

        self._post("/runs/log-batch", body)

    def log_metric(self, run_id: str, key: str, value: float, step: int = 0) -> None:
        self._post(
            "/runs/log-metric",
            {
                "run_id": run_id,
                "key": key,
                "value": value,
                "timestamp": _now_ms(),
                "step": step,
            },
        )

    def log_param(self, run_id: str, key: str, value: str) -> None:
        self._post(
            "/runs/log-parameter",
            {"run_id": run_id, "key": key, "value": value},
        )

    def set_tag(self, run_id: str, key: str, value: str) -> None:
        self._post(
            "/runs/set-tag",
            {"run_id": run_id, "key": key, "value": value},
        )

    # -- Run operations -----------------------------------------------------

    @staticmethod
    def _run_info(raw: dict[str, Any]) -> RunInfo:
        """Map a ``run.info`` payload onto RunInfo.

        Shared by ``get_run`` and ``search_runs``: both return the same object,
        so a caller can search for a run and then read it without converting.
        """
        return RunInfo(
            run_id=raw.get("run_id", ""),
            experiment_id=raw.get("experiment_id", ""),
            run_name=raw.get("run_name", ""),
            status=raw.get("status", ""),
            start_time=raw.get("start_time", 0),
            end_time=raw.get("end_time", 0),
            artifact_uri=raw.get("artifact_uri", ""),
            lifecycle_stage=raw.get("lifecycle_stage", ""),
        )

    def get_run(self, run_id: str) -> RunInfo:
        """Fetch run metadata by run_id."""
        data = self._get("/runs/get", {"run_id": run_id})
        return self._run_info(data.get("run", {}).get("info", {}))

    def search_runs(
        self,
        experiment_ids: Iterable[str],
        filter_string: str = "",
        max_results: int = 1000,
        order_by: Iterable[str] = (),
    ) -> list[RunInfo]:
        """Search runs in the given experiments and return their metadata.

        ``filter_string`` uses the MLflow search grammar, e.g.
        ``"attributes.status = 'FINISHED'"`` or a tag comparison on
        ``mlflow.runName``. An empty filter matches every run. ``max_results`` caps the total returned across pages; the
        server pages internally, so a large cap costs one request per page.
        ``order_by`` takes MLflow order clauses such as
        ``"attributes.start_time DESC"``.
        """
        if max_results < 1:
            raise ValueError("max_results must be >= 1")
        ids = [str(experiment_id) for experiment_id in experiment_ids]
        if not ids:
            raise ValueError("at least one experiment_id is required")

        runs: list[RunInfo] = []
        page_token = ""
        # Materialised once: an iterator over the order clauses would be consumed
        # by the first request, so the later pages would be ordered by MLflow's
        # default (descending start_time) instead of what the caller asked for.
        ordering = list(order_by)
        while True:
            body: dict[str, Any] = {
                "experiment_ids": ids,
                "max_results": min(max_results - len(runs), _SEARCH_PAGE_LIMIT),
            }
            if filter_string:
                body["filter"] = filter_string
            if ordering:
                body["order_by"] = ordering
            if page_token:
                body["page_token"] = page_token

            data = self._post("/runs/search", body)
            for run in data.get("runs", []):
                runs.append(self._run_info(run.get("info", {})))
                if len(runs) >= max_results:
                    return runs

            page_token = data.get("next_page_token", "") or ""
            if not page_token or not data.get("runs"):
                return runs

    # -- Artifact operations ------------------------------------------------

    @staticmethod
    def _artifact_server_path(
        artifact_uri: str,
        artifact_path: str,
        *,
        experiment_id: str = "",
        run_id: str = "",
    ) -> str:
        """Compute an MLflow Artifacts server path from a run's artifact_uri.

        The same path addresses an artifact for both PUT (upload) and GET
        (download): the artifacts server serves what the upload wrote.

        The caller's path is validated first (see ``validate_artifact_path``), so
        this resolves inside one run's artifact root and cannot be steered into
        another run's — or another workspace's — directory.

        The ODH fork embeds workspace-scoped paths in ``artifact_uri``::

            mlflow-artifacts:/workspaces/{workspace}/{experiment_id}/{run_id}/artifacts

        When bypassing the sidecar (talking directly to the MLflow service), the
        full workspace-scoped path MUST be preserved.  The sidecar normally injects
        the workspace prefix on the caller's behalf, but without it the path must
        include ``workspaces/{name}/`` or the PUT silently succeeds without storing.

        Upstream MLflow 3.x may instead return a local filesystem path or an HTTP
        proxied artifact root. When the URI is not ``mlflow-artifacts:``, fall back
        to ``{experiment_id}/{run_id}/artifacts/{path}``, adding the
        ``workspaces/{name}/`` prefix only when ``MLFLOW_WORKSPACE`` is set.
        """
        artifact_path = validate_artifact_path(artifact_path)
        # Percent-encode the caller's path before it is interpolated into a URL:
        # a '#' would start a fragment, so the GET would ask for everything
        # before it, and a '?' would turn the rest into a query string. '/' keeps
        # its meaning as a separator. The server decodes the path again, which is
        # why validate_artifact_path already refuses a '%2e%2e' that only becomes
        # '..' after decoding.
        encoded = quote(artifact_path, safe="/")
        anchor = f"{_ARTIFACTS_API}/"

        if artifact_uri.startswith("mlflow-artifacts:/"):
            path = artifact_uri.removeprefix("mlflow-artifacts:/")
            run_root = path.lstrip("/")
            return f"{_ARTIFACTS_API}/{run_root}/{encoded}"

        if anchor in artifact_uri:
            run_root = artifact_uri.split(anchor, 1)[1].rstrip("/")
            return f"{_ARTIFACTS_API}/{run_root}/{encoded}"

        if experiment_id and run_id:
            workspace = os.environ.get("MLFLOW_WORKSPACE")
            if workspace:
                return f"{_ARTIFACTS_API}/workspaces/{workspace}/{experiment_id}/{run_id}/artifacts/{encoded}"
            return f"{_ARTIFACTS_API}/{experiment_id}/{run_id}/artifacts/{encoded}"

        raise ValueError(
            f"Cannot resolve artifact upload path from artifact_uri={artifact_uri!r}; "
            "expected mlflow-artifacts URI or run experiment_id/run_id"
        )

    def _put_artifact(
        self,
        path: str,
        content: bytes | Iterable[bytes],
        content_type: str,
        *,
        content_length: int | None = None,
    ) -> None:
        """Raw PUT to the MLflow Artifacts server."""
        url = f"{self._tracking_uri}{path}"
        headers = {"Content-Type": content_type}
        if content_length is not None:
            headers["Content-Length"] = str(content_length)
        logger.debug("PUT artifact url=%s content_type=%s", url, content_type)
        resp = self._client.put(url, content=content, headers=headers)
        logger.debug(
            "PUT artifact response: %s %s",
            resp.status_code,
            resp.text[:200] if resp.text else "",
        )
        self._handle(resp)

    def upload_artifact(
        self,
        run_id: str,
        artifact_path: str,
        content: bytes | Iterable[bytes],
        content_type: str = "application/octet-stream",
        *,
        content_length: int | None = None,
    ) -> None:
        """Upload content to the MLflow Artifacts server.

        ``artifact_path`` is the destination path relative to the run's
        artifact root, e.g. ``"results/output.json"``.

        The run's ``artifact_uri`` is resolved first so the file lands at the
        correct path in the artifact store (the ODH fork ignores ``?run_id=``
        for storage path resolution).
        When supplying an iterable, ``content_length`` can specify its known
        total byte length without buffering it.
        """
        validate_artifact_path(artifact_path)
        run_info = self.get_run(run_id)
        path = self._artifact_server_path(
            run_info.artifact_uri,
            artifact_path,
            experiment_id=run_info.experiment_id,
            run_id=run_info.run_id,
        )
        self._put_artifact(path, content, content_type, content_length=content_length)
        logger.debug("Uploaded artifact %s for run %s", artifact_path, run_id)

    def upload_artifact_file(
        self,
        run_id: str,
        artifact_path: str,
        local_path: str | Path,
        content_type: str | None = None,
    ) -> None:
        """Upload a local file to the MLflow Artifacts server.

        An explicit Content-Type overrides inference from the source extension;
        unknown types fall back to ``application/octet-stream``. The SDK opens
        and closes the source file and reads it in bounded 64 KiB chunks.
        Content-Length comes from the opened file's size, including zero for
        empty files. Keep the file complete and unchanged during the upload.
        """
        local_path = Path(local_path)
        if content_type is None:
            content_type = (
                mimetypes.guess_type(str(local_path))[0] or "application/octet-stream"
            )
        with local_path.open("rb") as f:
            self.upload_artifact(
                run_id,
                artifact_path,
                iter(lambda: f.read(65536), b""),
                content_type,
                content_length=os.fstat(f.fileno()).st_size,
            )

    def _stream_artifact(
        self,
        path: str,
        sink: Callable[[Iterator[bytes]], None],
        *,
        max_bytes: int | None = None,
    ) -> int:
        """Stream an artifact GET into ``sink``, following redirects.

        A server backed by an object store answers with a redirect to a
        presigned URL, so redirects must be followed here; the default httpx
        behaviour would return the 307 body instead of the artifact. The
        ``Accept`` header is relaxed because the client sends
        ``application/json`` by default and a CSV artifact is not JSON.

        The body is handed over in chunks and never assembled in memory, which
        is what makes a multi-gigabyte artifact safe to download: the sink
        decides whether it becomes bytes or a file. ``max_bytes`` is checked
        against ``Content-Length`` before the first chunk and enforced again
        while streaming, for servers that do not send a length.
        """
        url = f"{self._tracking_uri}{path}"
        logger.debug("GET artifact url=%s", url)
        with self._client.stream(
            "GET",
            url,
            headers={"Accept": "*/*"},
            follow_redirects=True,
        ) as resp:
            if not (200 <= resp.status_code < 300):
                # Bound the error read: a proxy that answers an error with a
                # large body must not turn a failed download into a memory
                # problem.
                raw = _read_error_body(resp)
                try:
                    decoded = json.loads(raw)
                except Exception:
                    decoded = None
                # JSON is not necessarily an object: `[]`, `null` and a bare
                # number all decode, and .get() on them would surface as an
                # AttributeError rather than the API error the caller handles.
                body = decoded if isinstance(decoded, dict) else {}
                raise MLflowAPIError(
                    status_code=resp.status_code,
                    error_code=body.get("error_code", "UNKNOWN"),
                    message=body.get(
                        "message",
                        raw.decode("utf-8", "replace") or resp.reason_phrase,
                    ),
                )

            declared = _content_length(resp.headers.get("Content-Length"))
            if max_bytes is not None and declared is not None and declared > max_bytes:
                raise ValueError(
                    f"artifact {path!r} is {declared} bytes, over the "
                    f"max_bytes limit of {max_bytes}"
                )

            state = {"total": 0}

            def counted() -> Iterator[bytes]:
                for chunk in resp.iter_bytes(_DOWNLOAD_CHUNK_SIZE):
                    state["total"] += len(chunk)
                    if max_bytes is not None and state["total"] > max_bytes:
                        raise ValueError(
                            f"artifact {path!r} exceeded the max_bytes limit of "
                            f"{max_bytes} while downloading"
                        )
                    yield chunk

            sink(counted())
            return state["total"]

    def _get_artifact_bytes(self, path: str, max_bytes: int | None = None) -> bytes:
        """Raw GET against the MLflow Artifacts server, in one buffer."""
        buffer = io.BytesIO()
        self._stream_artifact(
            path, lambda chunks: _write_chunks(buffer, chunks), max_bytes=max_bytes
        )
        return buffer.getvalue()

    def download_artifact(self, run_id: str, artifact_path: str) -> bytes:
        """Download one artifact from a run and return its raw bytes.

        ``artifact_path`` is relative to the run's artifact root and is the
        same value ``upload_artifact`` takes, so a file written as
        ``"datasets/qa.jsonl"`` is read back with the same path. An absent
        artifact raises ``MLflowAPIError`` with ``status_code == 404``.
        """
        validate_artifact_path(artifact_path)
        run_info = self.get_run(run_id)
        path = self._artifact_server_path(
            run_info.artifact_uri,
            artifact_path,
            experiment_id=run_info.experiment_id,
            run_id=run_info.run_id,
        )
        content = self._get_artifact_bytes(path)
        logger.debug("Downloaded artifact %s for run %s", artifact_path, run_id)
        return content

    def download_artifact_to_file(
        self,
        run_id: str,
        artifact_path: str,
        destination: str | Path,
        *,
        overwrite: bool = False,
        max_bytes: int | None = None,
    ) -> Path:
        """Download one artifact straight to a file, without buffering it.

        The bytes are streamed to disk in chunks, so an artifact larger than the
        pod's memory limit still downloads; use this instead of
        ``download_artifact`` for anything that is not small.

        The file appears complete or not at all: the download goes to a
        temporary file in the destination directory and is renamed on success, so
        a failed or interrupted transfer cannot leave a truncated artifact that
        looks like a usable one. ``overwrite=False`` refuses to replace an
        existing file rather than silently discarding a previous download.
        ``max_bytes`` caps the size, checked from ``Content-Length`` when the
        server sends one and enforced while streaming otherwise.
        """
        target = Path(destination)
        if target.exists() and not overwrite:
            raise FileExistsError(
                f"{target} already exists; pass overwrite=True to replace it"
            )
        if target.is_dir():
            raise IsADirectoryError(f"{target} is a directory")
        validate_artifact_path(artifact_path)
        run_info = self.get_run(run_id)
        path = self._artifact_server_path(
            run_info.artifact_uri,
            artifact_path,
            experiment_id=run_info.experiment_id,
            run_id=run_info.run_id,
        )

        target.parent.mkdir(parents=True, exist_ok=True)
        handle = tempfile.NamedTemporaryFile(
            dir=target.parent,
            prefix=f".{target.name}.",
            suffix=".part",
            delete=False,
        )
        partial = Path(handle.name)
        try:
            with handle:

                def write(chunks: Iterator[bytes]) -> None:
                    for chunk in chunks:
                        handle.write(chunk)

                self._stream_artifact(path, write, max_bytes=max_bytes)
            _publish(partial, target, overwrite=overwrite)
        except BaseException:
            partial.unlink(missing_ok=True)
            raise
        logger.debug(
            "Downloaded artifact %s for run %s to %s", artifact_path, run_id, target
        )
        return target

    def list_artifacts(self, run_id: str, path: str = "") -> list[ArtifactInfo]:
        """List artifacts for a run, optionally scoped to a sub-path."""
        params: dict[str, str] = {"run_id": run_id}
        if path:
            params["path"] = path
        data = self._get("/artifacts/list", params)
        return [
            ArtifactInfo(
                path=f.get("path", ""),
                is_dir=f.get("is_dir", False),
                file_size=f.get("file_size", 0),
            )
            for f in data.get("files", [])
        ]

    # -- Trace operations (delegated to namespace) ---------------------------

    @property
    def traces(self) -> TracesNamespace:
        """Namespace for trace operations: ``client.traces.search(...)``, etc."""
        return self._traces


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _to_ms(val: Any) -> int:
    """Coerce a timing value to integer milliseconds.

    MLflow v2 returns integer ms; MLflow v3 returns ``request_time`` as an
    ISO-8601 string (e.g. ``"2026-07-22T17:17:14.010Z"``) and
    ``execution_duration`` as a duration string (e.g. ``"0.001s"``).
    """
    if not val:
        return 0
    if isinstance(val, int | float):
        return int(val)
    s = str(val).strip()
    if s.endswith("s"):
        try:
            return int(float(s[:-1]) * 1000)
        except ValueError:
            return 0
    if "T" in s:
        try:
            dt = datetime.datetime.fromisoformat(s.replace("Z", "+00:00"))
            return int(dt.timestamp() * 1000)
        except (ValueError, OSError):
            return 0
    try:
        return int(s)
    except (ValueError, TypeError):
        return 0


def _unwrap_proto_value(val: Any) -> Any:
    """Recursively unwrap a protobuf-style attribute value to plain Python."""
    if not isinstance(val, dict):
        return val
    for scalar in (
        "string_value",
        "bytes_value",
        "int_value",
        "double_value",
        "bool_value",
    ):
        if scalar in val:
            return val[scalar]
    if "kvlist_value" in val:
        entries = val["kvlist_value"].get("values", [])
        return {e["key"]: _unwrap_proto_value(e.get("value", {})) for e in entries}
    if "array_value" in val:
        return [_unwrap_proto_value(v) for v in val["array_value"].get("values", [])]
    return val


def _normalize_spans(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert protobuf-style span attributes to top-level fields.

    MLflow v3 returns span attributes as a list of ``{key, value}`` pairs
    using protobuf wrapper types.  Downstream consumers (e.g. CLEAR) expect
    flat dicts with top-level ``inputs``, ``outputs``, and ``span_type``.
    """
    normalized: list[dict[str, Any]] = []
    for span in spans:
        raw_attrs = span.get("attributes") or []
        if isinstance(raw_attrs, list):
            attrs: dict[str, Any] = {}
            for item in raw_attrs:
                if isinstance(item, dict) and "key" in item:
                    attrs[str(item["key"])] = _unwrap_proto_value(item.get("value", {}))
        elif isinstance(raw_attrs, dict):
            attrs = dict(raw_attrs)
        else:
            attrs = {}

        span_type = attrs.pop("mlflow.spanType", span.get("span_type", "UNKNOWN"))
        inputs = attrs.pop("mlflow.spanInputs", span.get("inputs", {}))
        outputs = attrs.pop("mlflow.spanOutputs", span.get("outputs", {}))

        out = dict(span)
        out["attributes"] = attrs
        out["span_type"] = span_type
        out["inputs"] = inputs
        out["outputs"] = outputs
        normalized.append(out)
    return normalized


def _kv_list_to_dict(items: Any) -> dict[str, str]:
    """Convert MLflow tag/metadata lists or dicts to a string map."""
    if isinstance(items, dict):
        return {str(k): str(v) for k, v in items.items()}
    if not isinstance(items, list):
        return {}
    result: dict[str, str] = {}
    for item in items:
        if isinstance(item, dict):
            result[str(item.get("key", ""))] = str(item.get("value", ""))
    return result


def _parse_trace(raw: dict[str, Any]) -> Trace:
    """Build a ``Trace`` from the MLflow REST API JSON shape.

    Accepts v2 search results (flat trace objects), wrapped ``info`` payloads,
    and ``/traces/{id}/info`` responses (``trace_info`` envelope).
    """
    if "trace" in raw and isinstance(raw["trace"], dict):
        raw = raw["trace"]

    if "trace_info" in raw:
        info_raw = raw["trace_info"]
        data: dict[str, Any] = (
            {"spans": raw["spans"]} if raw.get("spans") is not None else {}
        )
    elif "info" in raw:
        info_raw = raw["info"]
        data = raw.get("data", {})
    elif "request_id" in raw or "trace_id" in raw:
        info_raw = raw
        data = raw.get("data", {})
    else:
        info_raw = {}
        data = raw.get("data", {})

    request_id = str(info_raw.get("request_id") or info_raw.get("trace_id") or "")

    experiment_id = str(info_raw.get("experiment_id") or "")
    if not experiment_id:
        trace_location = info_raw.get("trace_location")
        if isinstance(trace_location, dict):
            mlflow_exp = trace_location.get("mlflow_experiment")
            if isinstance(mlflow_exp, dict):
                experiment_id = str(mlflow_exp.get("experiment_id") or "")

    status = str(info_raw.get("status") or info_raw.get("state") or "")

    info = TraceInfo(
        request_id=request_id,
        experiment_id=experiment_id,
        timestamp_ms=_to_ms(
            info_raw.get("timestamp_ms") or info_raw.get("request_time")
        ),
        execution_time_ms=_to_ms(
            info_raw.get("execution_time_ms") or info_raw.get("execution_duration")
        ),
        status=status,
        tags=_kv_list_to_dict(info_raw.get("tags")),
        request_metadata=_kv_list_to_dict(
            info_raw.get("request_metadata") or info_raw.get("trace_metadata")
        ),
    )
    if "spans" in data and isinstance(data["spans"], list):
        data = {**data, "spans": _normalize_spans(data["spans"])}

    return Trace(info=info, data=data)


def _now_ms() -> int:
    return int(time.time() * 1000)


# ---------------------------------------------------------------------------
# Traces namespace
# ---------------------------------------------------------------------------

_TRACE_PARAM_EXPERIMENT_ID = "mlflow_traces_experiment_id"
_TRACE_PARAM_EXPERIMENT_NAME = "mlflow_traces_experiment_name"
_TRACE_PARAM_MAX_RESULTS = "mlflow_traces_max_results"
_TRACE_PARAM_FILTER = "mlflow_traces_filter"
_TRACE_PARAM_RUN_ID = "mlflow_traces_run_id"


class TracesNamespace:
    """Trace operations on an ``MlflowClient``.

    Access via ``client.traces``::

        traces, token = client.traces.search(experiment_ids=["1"])
        trace = client.traces.get("tr-abc", experiment_id="1")
        out = client.traces.materialize(params, "/tmp/out")
        request_id = client.traces.create(exp_id, spans=[...])
        request_id = client.traces.upload_trace_file(exp_id, "trace.json")
    """

    def __init__(self, client: MlflowClient) -> None:
        self._client = client

    def search(
        self,
        experiment_ids: list[str],
        max_results: int = 100,
        filter_string: str | None = None,
        order_by: list[str] | None = None,
        page_token: str | None = None,
    ) -> tuple[list[Trace], str | None]:
        """Search traces via ``GET /api/2.0/mlflow/traces``.

        Returns (traces, next_page_token).  Token is ``None`` when there
        are no more pages. Legacy traces may appear in search results
        even when their spans are unavailable to :meth:`get`.
        """
        params: dict[str, str] = {
            "experiment_ids": ",".join(experiment_ids),
            "max_results": str(max_results),
        }
        if filter_string:
            params["filter"] = filter_string
        if order_by:
            params["order_by"] = ",".join(order_by)
        if page_token:
            params["page_token"] = page_token

        data = self._client._get("/traces", params)
        traces: list[Trace] = []
        for raw in data.get("traces", []):
            traces.append(_parse_trace(raw))

        next_token = data.get("next_page_token") or None
        return traces, next_token

    def get(self, request_id: str, experiment_id: str = "") -> Trace:
        """Fetch a single trace with spans via ``GET /api/3.0/mlflow/traces/get``.

        .. deprecated::
            ``experiment_id`` is unused by the v3 API (which resolves traces
            by ``trace_id`` alone). It is kept only for backwards
            compatibility with existing callers and will be removed in a
            future release.
        """
        try:
            data = self._client._get_v3(
                "/traces/get",
                {"trace_id": request_id},
            )
        except MLflowAPIError as exc:
            if (
                exc.status_code == 500
                and exc.error_code == "INTERNAL_ERROR"
                and exc.message == "Trace data not stored in tracking store"
            ):
                raise MLflowAPIError(
                    exc.status_code,
                    exc.error_code,
                    "Trace data is unavailable in the MLflow v3 trace store. "
                    "For traces written through the legacy API, record them again "
                    "using OTLP or client.traces.create().",
                ) from exc
            raise
        return _parse_trace(data)

    def create(
        self,
        experiment_id: str,
        spans: list[dict[str, Any]],
        *,
        timestamp_ms: int | None = None,
        execution_time_ms: int | None = None,
        tags: dict[str, str] | None = None,
    ) -> str:
        """Create a trace with spans via the MLflow OTLP + v3 API.

        Uses a two-step approach (mirroring the official MLflow SDK):
          1. POST /v1/traces  – uploads span data via OTLP JSON
          2. POST /api/3.0/mlflow/traces – registers trace metadata

        Each span dict should contain:
          - name: str
          - span_id: str (hex, 16 chars)
          - parent_span_id: str | None (None for root span)
          - start_time_unix_nano: int
          - end_time_unix_nano: int
          - attributes: dict[str, Any] (should include mlflow.spanType,
            mlflow.spanInputs, mlflow.spanOutputs, and gen_ai.* for LLM spans)
          - status: str ("OK" or "ERROR", default "OK")

        Returns the trace request_id assigned by the server.
        """
        ts = timestamp_ms or _now_ms()
        exec_ms = execution_time_ms or 0

        trace_id = uuid.uuid4().hex

        # Step 1: Upload spans via OTLP protobuf (POST /v1/traces)
        from opentelemetry.proto.collector.trace.v1 import trace_service_pb2
        from opentelemetry.proto.common.v1 import common_pb2
        from opentelemetry.proto.resource.v1 import resource_pb2
        from opentelemetry.proto.trace.v1 import trace_pb2

        def _kv(key: str, val: Any) -> common_pb2.KeyValue:
            if isinstance(val, str):
                return common_pb2.KeyValue(
                    key=key, value=common_pb2.AnyValue(string_value=val)
                )
            elif isinstance(val, bool):
                return common_pb2.KeyValue(
                    key=key, value=common_pb2.AnyValue(bool_value=val)
                )
            elif isinstance(val, int):
                return common_pb2.KeyValue(
                    key=key, value=common_pb2.AnyValue(int_value=val)
                )
            elif isinstance(val, float):
                return common_pb2.KeyValue(
                    key=key, value=common_pb2.AnyValue(double_value=val)
                )
            else:
                return common_pb2.KeyValue(
                    key=key,
                    value=common_pb2.AnyValue(
                        string_value=json.dumps(val, default=str)
                    ),
                )

        proto_spans: list[Any] = []
        for span in spans:
            attrs = span.get("attributes", {})
            kv_attrs = [_kv(k, v) for k, v in attrs.items()]

            parent = span.get("parent_span_id")
            if not parent:
                kv_attrs.append(_kv("mlflow.experimentId", experiment_id))
            kv_attrs.append(_kv("mlflow.traceRequestId", f"tr-{trace_id}"))

            span_id_hex = span.get("span_id", uuid.uuid4().hex[:16])
            status_str = span.get("status", "OK")
            if status_str == "ERROR":
                status_code = trace_pb2.Status.STATUS_CODE_ERROR
            else:
                status_code = trace_pb2.Status.STATUS_CODE_OK

            proto_span = trace_pb2.Span(
                trace_id=bytes.fromhex(trace_id),
                span_id=bytes.fromhex(span_id_hex),
                parent_span_id=bytes.fromhex(parent) if parent else b"",
                name=span.get("name", "span"),
                start_time_unix_nano=span.get("start_time_unix_nano", 0),
                end_time_unix_nano=span.get("end_time_unix_nano", 0),
                attributes=kv_attrs,
                status=trace_pb2.Status(code=status_code),
            )
            proto_spans.append(proto_span)

        resource = resource_pb2.Resource(
            attributes=[
                _kv("telemetry.sdk.language", "python"),
                _kv("telemetry.sdk.name", "mlflow"),
                _kv("telemetry.sdk.version", "3.14.0"),
            ]
        )

        export_request = trace_service_pb2.ExportTraceServiceRequest(
            resource_spans=[
                trace_pb2.ResourceSpans(
                    resource=resource,
                    scope_spans=[trace_pb2.ScopeSpans(spans=proto_spans)],
                )
            ]
        )

        url = f"{self._client._tracking_uri}/v1/traces"
        headers = {
            "x-mlflow-experiment-id": experiment_id,
            "Content-Type": "application/x-protobuf",
        }
        resp = self._client._client.post(
            url, content=export_request.SerializeToString(), headers=headers
        )
        if resp.status_code >= 400:
            raise MLflowAPIError(resp.status_code, "OTLP_ERROR", resp.text)

        request_id = f"tr-{trace_id}"

        # Step 2: Register trace metadata via POST /api/3.0/mlflow/traces
        root_inputs: str = "{}"
        root_outputs: str = "{}"
        for span in spans:
            if not span.get("parent_span_id"):
                attrs = span.get("attributes", {})
                ri = attrs.get("mlflow.spanInputs", "{}")
                ro = attrs.get("mlflow.spanOutputs", "{}")
                root_inputs = ri if isinstance(ri, str) else json.dumps(ri, default=str)
                root_outputs = (
                    ro if isinstance(ro, str) else json.dumps(ro, default=str)
                )
                break

        trace_metadata = [
            {"key": "mlflow.traceInputs", "value": root_inputs},
            {"key": "mlflow.traceOutputs", "value": root_outputs},
            {"key": "mlflow.source.type", "value": "LOCAL"},
            {"key": "mlflow.trace_schema.version", "value": "3"},
        ]
        trace_tags = [{"key": k, "value": v} for k, v in (tags or {}).items()]

        now_iso = time.strftime("%Y-%m-%dT%H:%M:%S.000Z", time.gmtime(ts / 1000))
        trace_info_body = {
            "trace": {
                "trace_info": {
                    "trace_id": request_id,
                    "trace_location": {
                        "type": "MLFLOW_EXPERIMENT",
                        "mlflow_experiment": {"experiment_id": experiment_id},
                    },
                    "request_time": now_iso,
                    "execution_duration": f"{exec_ms / 1000}s",
                    "state": "OK",
                    "trace_metadata": trace_metadata,
                    "tags": trace_tags,
                    "request_preview": root_inputs[:100],
                    "response_preview": root_outputs[:100],
                }
            }
        }

        self._client._post_v3("/traces", trace_info_body)
        return request_id

    def upload_trace_file(
        self,
        experiment_id: str,
        trace_path: str | Path,
    ) -> str:
        """Upload a trace JSON file to MLflow.

        Accepts files in the standard format with ``info`` and ``data.spans``
        sections (as produced by ``materialize`` or the MLflow UI export).
        Handles both hex and base64-encoded span IDs.

        Returns the request_id of the created trace.
        """
        path = Path(trace_path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        spans_raw = raw.get("data", {}).get("spans", [])
        if not spans_raw:
            raise ValueError(f"No spans found in {path}")

        info = raw.get("info", {})
        tags = info.get("tags", {})
        if isinstance(tags, list):
            tags = {t["key"]: t["value"] for t in tags if "key" in t}

        def _decode_span_id(val: str | None) -> str | None:
            """Convert base64 or hex span ID to 16-char hex."""
            if not val:
                return None
            val_lower = val.lower()
            if len(val_lower) == 16 and all(c in "0123456789abcdef" for c in val_lower):
                return val_lower
            try:
                decoded = base64.b64decode(val, validate=True)
                if len(decoded) == 8:
                    return decoded.hex()
            except Exception:
                pass
            return uuid.uuid4().hex[:16]

        exec_ms = _to_ms(
            info.get("execution_time_ms")
            or info.get("execution_duration_ms")
            or info.get("execution_duration")
        )
        ts_ms = _to_ms(info.get("timestamp_ms") or info.get("request_time")) or None

        span_dicts: list[dict[str, Any]] = []
        for s in spans_raw:
            attrs = dict(s.get("attributes", {}))
            status_raw = s.get("status", "OK")
            if isinstance(status_raw, dict):
                status_raw = (
                    "OK" if status_raw.get("code", "").endswith("OK") else "ERROR"
                )

            span_dicts.append(
                {
                    "name": s.get("name", "span"),
                    "span_id": _decode_span_id(s.get("span_id"))
                    or uuid.uuid4().hex[:16],
                    "parent_span_id": _decode_span_id(s.get("parent_span_id")),
                    "start_time_unix_nano": s.get("start_time_unix_nano", 0),
                    "end_time_unix_nano": s.get("end_time_unix_nano", 0),
                    "attributes": attrs,
                    "status": status_raw,
                }
            )

        return self.create(
            experiment_id=experiment_id,
            spans=span_dicts,
            timestamp_ms=ts_ms,
            execution_time_ms=exec_ms or 0,
            tags=tags if isinstance(tags, dict) else None,
        )

    @staticmethod
    def is_source_configured(parameters: dict[str, Any] | None) -> bool:
        """True when job parameters reference an MLflow experiment for trace input."""
        if not parameters:
            return False
        exp_id = parameters.get(_TRACE_PARAM_EXPERIMENT_ID)
        if exp_id is not None and str(exp_id).strip():
            return True
        name = parameters.get(_TRACE_PARAM_EXPERIMENT_NAME)
        return isinstance(name, str) and bool(name.strip())

    def materialize(
        self,
        parameters: dict[str, Any],
        output_dir: str | Path,
    ) -> Path:
        """Fetch traces from MLflow and write one JSON file per trace.

        Returns the output directory (populated with ``tr-<id>.json`` files).
        """
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Resolve experiment ID
        exp_id_raw = parameters.get(_TRACE_PARAM_EXPERIMENT_ID)
        exp_name = parameters.get(_TRACE_PARAM_EXPERIMENT_NAME)
        if exp_id_raw is not None and str(exp_id_raw).strip():
            experiment_id = str(exp_id_raw).strip()
        elif isinstance(exp_name, str) and exp_name.strip():
            exp = self._client.get_experiment_by_name(exp_name.strip())
            if exp is None:
                raise ValueError(f"MLflow experiment not found: {exp_name.strip()!r}")
            experiment_id = exp.experiment_id
        else:
            raise ValueError(
                f"Set parameters.{_TRACE_PARAM_EXPERIMENT_ID} or "
                f"parameters.{_TRACE_PARAM_EXPERIMENT_NAME}"
            )

        max_results = int(parameters.get(_TRACE_PARAM_MAX_RESULTS, 500))
        filter_string = parameters.get(_TRACE_PARAM_FILTER)
        if not isinstance(filter_string, str) or not filter_string.strip():
            filter_string = None

        run_id = parameters.get(_TRACE_PARAM_RUN_ID)
        if isinstance(run_id, str) and run_id.strip():
            safe_run_id = run_id.strip().replace("'", "''")
            run_filter = f"attribute.run_id = '{safe_run_id}'"
            filter_string = (
                f"({filter_string}) AND ({run_filter})" if filter_string else run_filter
            )

        collected = 0
        page_token: str | None = None
        while collected < max_results:
            page_size = min(100, max_results - collected)
            traces, page_token = self.search(
                experiment_ids=[experiment_id],
                max_results=page_size,
                filter_string=filter_string,
                page_token=page_token,
            )
            if not traces:
                break
            # Fetch full span data for each trace in parallel to avoid N+1 I/O
            workers = min(len(traces), 10)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                future_to_id = {
                    pool.submit(
                        self.get,
                        trace.info.request_id,
                        experiment_id,
                    ): trace.info.request_id
                    for trace in traces
                }
                for future in as_completed(future_to_id):
                    try:
                        full_trace = future.result()
                    except Exception:
                        rid = future_to_id[future]
                        logger.warning(
                            "Failed to fetch trace %s, skipping", rid, exc_info=True
                        )
                        continue
                    tid = re.sub(r"[^a-zA-Z0-9_\-]", "_", full_trace.info.request_id)
                    if not tid:
                        tid = uuid.uuid4().hex
                    prefix = "" if tid.startswith("tr-") else "tr-"
                    file_path = out / f"{prefix}{tid}.json"
                    trace_dict = {
                        "info": {
                            "request_id": full_trace.info.request_id,
                            "experiment_id": full_trace.info.experiment_id,
                            "timestamp_ms": full_trace.info.timestamp_ms,
                            "execution_time_ms": full_trace.info.execution_time_ms,
                            "status": full_trace.info.status,
                            "tags": full_trace.info.tags,
                            "request_metadata": full_trace.info.request_metadata,
                        },
                        "data": full_trace.data,
                    }
                    file_path.write_text(
                        json.dumps(trace_dict, indent=2, default=str),
                        encoding="utf-8",
                    )
                    collected += 1
                    if collected >= max_results:
                        # Cancel remaining in-flight fetches
                        for f in future_to_id:
                            f.cancel()
                        break
            if not page_token:
                break

        if collected == 0:
            raise ValueError(
                f"No traces returned from MLflow (experiment_id={experiment_id!r}, "
                f"filter={filter_string!r}). Confirm traces exist."
            )

        logger.info(
            "Materialized %d trace(s) from MLflow experiment %s -> %s",
            collected,
            experiment_id,
            out,
        )
        return out
