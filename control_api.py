"""Authenticated loopback model-control and OpenAI proxy API.

The HTTP server owns no Qt objects.  Request threads communicate with the GUI
through callbacks; the Qt launcher implements those callbacks with queued
signals and completion events.  This keeps every widget/process-list mutation on
the GUI thread while allowing ordinary OpenAI clients to block until a requested
model has loaded.
"""

from __future__ import annotations

import hmac
import http.client
import ipaddress
import json
import math
import os
import socket
import tempfile
import threading
import time
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
from urllib.parse import SplitResult, parse_qs, unquote, urlsplit

from autotuner_version import VERSION

_CONTROL_BODY_LIMIT = 1024 * 1024
_MIN_SWITCH_TIMEOUT_S = 1.0
_MAX_SWITCH_TIMEOUT_S = 24 * 60 * 60.0
DISCOVERY_SCHEMA = 1
DISCOVERY_FILE_NAME = "control_api.json"
#: Canonical execution-backend identifiers advertised by ``/api/v1/runtimes``.
RUNTIME_BACKENDS = (
    "vulkan",
    "hip",
    "cuda",
    "sycl",
    "metal",
    "opencl",
    "cpu",
    "unknown",
)
_PROXY_BODY_LIMIT = 128 * 1024 * 1024
_COPY_BUFFER = 64 * 1024
_UPSTREAM_TIMEOUT_S = 900.0
_HOP_BY_HOP_HEADERS = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailer",
    "transfer-encoding",
    "upgrade",
}


class ControlApiError(RuntimeError):
    """An expected HTTP/control-plane failure with a stable status code.

    ``backend_untouched`` marks a switch rejection that happened before the
    GUI stopped or started any llama-server (busy, hardware pending, unknown
    model/runtime). The API then restores the previously active model instead
    of reporting "no active model" while that server keeps serving.
    """

    def __init__(
        self,
        message: str,
        *,
        status: int = 500,
        code: str = "api_error",
        backend_untouched: bool = False,
    ):
        super().__init__(message)
        self.status = int(status)
        self.code = code
        self.backend_untouched = bool(backend_untouched)


@dataclass(frozen=True)
class ApiModel:
    """A stable external model ID mapped to one scanned AutoTuner model."""

    id: str
    name: str
    path: str
    context_window: int
    max_tokens: int = 16_384
    reasoning: bool = False
    input_types: Tuple[str, ...] = ("text",)
    runnable: bool = True
    unavailable_reason: str = ""
    # Optional descriptive fields for control clients (benchmark campaigns,
    # model switchers). Unknown values are advertised as ``null``.
    size_bytes: int = 0
    quant: str = ""
    params_b: float = 0.0
    family: str = ""
    architecture: str = ""
    default_runtime_id: str = ""
    is_moe: bool = False
    expert_count: int = 0
    expert_used_count_default: int = 0
    expert_used_count_overridable: bool = False
    indexer_top_k_default: int = 0
    indexer_kpool: int = 0
    available_loras: Tuple[Dict[str, Any], ...] = ()

    def openai_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "object": "model",
            "created": 0,
            "owned_by": "autotuner",
            "name": self.name,
            "context_window": max(1, int(self.context_window)),
            "max_tokens": max(1, int(self.max_tokens)),
            "reasoning": bool(self.reasoning),
            "input": list(self.input_types or ("text",)),
        }

    def control_dict(self) -> Dict[str, Any]:
        return {
            **self.openai_dict(),
            "path": self.path,
            "runnable": bool(self.runnable),
            "unavailable_reason": self.unavailable_reason,
            "size_bytes": int(self.size_bytes) if self.size_bytes > 0 else None,
            "quant": self.quant or None,
            "params_b": float(self.params_b) if self.params_b > 0 else None,
            "family": self.family or None,
            "architecture": self.architecture or None,
            "default_runtime_id": self.default_runtime_id or None,
            "is_moe": bool(self.is_moe),
            "expert_count": int(self.expert_count) if self.expert_count > 0 else None,
            "expert_used_count_default": (
                int(self.expert_used_count_default)
                if self.expert_used_count_default > 0
                else None
            ),
            "expert_used_count_overridable": bool(self.expert_used_count_overridable),
            "indexer_top_k_default": (
                int(self.indexer_top_k_default)
                if self.indexer_top_k_default > 0
                else None
            ),
            "indexer_kpool": int(self.indexer_kpool) if self.indexer_kpool > 1 else None,
            "available_loras": [dict(item) for item in self.available_loras],
            "lora_count": len(self.available_loras),
        }


@dataclass(frozen=True)
class ApiRuntime:
    """One discovered llama-server build selectable through ``/api/v1/switch``."""

    id: str
    label: str
    server_binary: str
    backend: str = "unknown"
    build: Optional[int] = None
    build_info: str = ""
    is_default: bool = False
    available: bool = True
    unavailable_reason: str = ""

    def runtime_dict(self) -> Dict[str, Any]:
        backend = str(self.backend or "unknown").strip().lower()
        if backend not in RUNTIME_BACKENDS:
            backend = "unknown"
        return {
            "id": self.id,
            "label": self.label,
            "server_binary": self.server_binary,
            "backend": backend,
            "build": f"b{int(self.build)}" if self.build else None,
            "build_number": int(self.build) if self.build else None,
            "build_info": self.build_info or None,
            "is_default": bool(self.is_default),
            "available": bool(self.available),
            "unavailable_reason": self.unavailable_reason,
        }


@dataclass
class ControlRequest:
    """One request handed from an HTTP thread to the Qt GUI thread."""

    action: str
    model_id: str = ""
    timeout_s: float = 300.0
    runtime_id: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    force_restart: bool = False
    created_at: float = field(default_factory=time.monotonic, init=False)
    _event: threading.Event = field(default_factory=threading.Event, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)
    _result: Optional[Dict[str, Any]] = field(default=None, init=False)
    _error: Optional[ControlApiError] = field(default=None, init=False)

    @property
    def done(self) -> bool:
        return self._event.is_set()

    @property
    def deadline(self) -> float:
        return self.created_at + max(0.1, float(self.timeout_s))

    def complete(self, result: Optional[Dict[str, Any]] = None) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._result = dict(result or {})
            self._event.set()

    def fail(
        self,
        message: str,
        *,
        status: int = 500,
        code: str = "switch_failed",
        backend_untouched: bool = False,
    ) -> None:
        with self._lock:
            if self._event.is_set():
                return
            self._error = ControlApiError(
                message,
                status=status,
                code=code,
                backend_untouched=backend_untouched,
            )
            self._event.set()

    def wait(self) -> Dict[str, Any]:
        if not self._event.wait(max(0.1, float(self.timeout_s))):
            timeout = ControlApiError(
                "AutoTuner did not finish the model operation before the timeout.",
                status=504,
                code="switch_timeout",
            )
            timed_out = False
            with self._lock:
                if not self._event.is_set():
                    self._error = timeout
                    self._event.set()
                    timed_out = True
            if timed_out:
                raise timeout
        if self._error is not None:
            raise self._error
        return dict(self._result or {})


#: ``switch_callback(model_id, timeout_s, options)``. ``options`` carries
#: ``runtime_id`` (empty keeps the GUI's selected build) and ``timeout_s``.
#: The result must contain ``backend_url`` and may contain ``alias``,
#: ``backend_api_key``, and a JSON-serialisable ``detail`` snapshot that is
#: merged into ``/api/v1/status`` while the model stays active.
SwitchCallback = Callable[[str, float, Dict[str, Any]], Dict[str, Any]]
StopCallback = Callable[[float], Dict[str, Any]]
SettingsCallback = Callable[[str, Dict[str, Any]], Dict[str, Any]]
LogCallback = Callable[[str], None]
RuntimeProbe = Callable[[ApiRuntime], ApiRuntime]


@dataclass
class ProxyLease:
    """Immutable backend snapshot that prevents model switches while in use."""

    backend_url: str
    alias: str
    backend_api_key: Optional[str]
    model_id: str
    _api: "ControlApiServer" = field(repr=False)
    _released: bool = field(default=False, init=False, repr=False)

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._api._release_proxy_lease()


class _ControlHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second AutoTuner bind the same loopback
    # port next to an active listener (connections then land on either
    # instance); exclusive use makes start() fail loudly instead.
    allow_reuse_address = os.name != "nt"

    def __init__(self, address: Tuple[str, int], api: "ControlApiServer") -> None:
        self.api = api
        super().__init__(address, _ControlRequestHandler)

    def server_bind(self) -> None:
        exclusive = getattr(socket, "SO_EXCLUSIVEADDRUSE", None)
        if os.name == "nt" and exclusive is not None:
            self.socket.setsockopt(socket.SOL_SOCKET, exclusive, 1)
        super().server_bind()


class ControlApiServer:
    """A small dependency-free, bearer-authenticated loopback gateway."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 1233,
        token: str,
        switch_callback: SwitchCallback,
        stop_callback: Optional[StopCallback] = None,
        log_callback: Optional[LogCallback] = None,
        switch_timeout_s: float = 300.0,
        runtime_probe: Optional[RuntimeProbe] = None,
        get_settings_callback: Optional[SettingsCallback] = None,
        update_settings_callback: Optional[SettingsCallback] = None,
        reset_settings_callback: Optional[SettingsCallback] = None,
        lora_updated_callback: Optional[Callable[[List[Dict[str, Any]]], None]] = None,
    ) -> None:
        self.host = _validated_loopback_host(host)
        self.port = int(port)
        if self.port < 0 or self.port > 65_535:
            raise ValueError("API port must be between 0 and 65535")
        if not isinstance(token, str) or len(token) < 16:
            raise ValueError("API token must contain at least 16 characters")
        self._token = token
        self._switch_callback = switch_callback
        self._stop_callback = stop_callback
        self._log_callback = log_callback
        self._runtime_probe = runtime_probe
        self._get_settings_callback = get_settings_callback
        self._update_settings_callback = update_settings_callback
        self._reset_settings_callback = reset_settings_callback
        self._lora_updated_callback = lora_updated_callback
        self.switch_timeout_s = max(1.0, float(switch_timeout_s))
        self._catalogue_lock = threading.RLock()
        self._models: Dict[str, ApiModel] = {}
        self._runtimes: Dict[str, ApiRuntime] = {}
        self._default_runtime_id = ""
        self._state_lock = threading.RLock()
        self._active_model_id = ""
        self._loading_model_id = ""
        self._active_origin = ""  # "" | "api" | "manual"
        self._loading_origin = ""
        self._active_runtime_id = ""
        self._backend_url = ""
        self._backend_alias = ""
        self._backend_api_key: Optional[str] = None
        self._active_detail: Dict[str, Any] = {}
        self._active_since = 0.0
        self._switch_lock = threading.Lock()
        self._inflight_requests = 0
        self._httpd: Optional[_ControlHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def token(self) -> str:
        return self._token

    @property
    def base_url(self) -> str:
        port = self.port
        if self._httpd is not None:
            port = int(self._httpd.server_address[1])
        host = f"[{self.host}]" if ":" in self.host else self.host
        return f"http://{host}:{port}"

    @property
    def running(self) -> bool:
        return bool(self._thread is not None and self._thread.is_alive())

    def start(self) -> str:
        if self.running:
            return self.base_url
        httpd = _ControlHTTPServer((self.host, self.port), self)
        self._httpd = httpd
        self.port = int(httpd.server_address[1])
        thread = threading.Thread(
            target=httpd.serve_forever,
            name="AutoTunerControlAPI",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        self._log(f"listening on {self.base_url}")
        return self.base_url

    def stop(self) -> None:
        httpd, thread = self._httpd, self._thread
        self._httpd = None
        self._thread = None
        if httpd is not None:
            httpd.shutdown()
            httpd.server_close()
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=5.0)
        self._log("stopped")

    def update_models(self, models: Iterable[ApiModel]) -> None:
        catalogue: Dict[str, ApiModel] = {}
        for model in models:
            if not isinstance(model, ApiModel):
                raise TypeError("catalogue entries must be ApiModel instances")
            if not model.id or model.id in catalogue:
                raise ValueError(f"duplicate or empty API model ID: {model.id!r}")
            catalogue[model.id] = model
        with self._catalogue_lock:
            self._models = catalogue

    def update_runtimes(
        self, runtimes: Iterable[ApiRuntime], default_runtime_id: str = ""
    ) -> None:
        catalogue: Dict[str, ApiRuntime] = {}
        for runtime in runtimes:
            if not isinstance(runtime, ApiRuntime):
                raise TypeError("runtime entries must be ApiRuntime instances")
            if not runtime.id or runtime.id in catalogue:
                raise ValueError(f"duplicate or empty runtime ID: {runtime.id!r}")
            catalogue[runtime.id] = runtime
        default_id = str(default_runtime_id or "")
        if default_id not in catalogue:
            default_id = next(
                (item.id for item in catalogue.values() if item.is_default), ""
            )
        with self._catalogue_lock:
            self._runtimes = catalogue
            self._default_runtime_id = default_id

    def runtimes(self, *, probe: bool = False) -> List[ApiRuntime]:
        with self._catalogue_lock:
            values = list(self._runtimes.values())
        if probe and self._runtime_probe is not None and values:
            probe_fn = self._runtime_probe

            def _probe_one(runtime: ApiRuntime) -> ApiRuntime:
                try:
                    return probe_fn(runtime)
                except Exception as exc:  # pragma: no cover - defensive
                    self._log(f"runtime probe failed for {runtime.id}: {exc}")
                    return runtime

            if len(values) == 1:
                values = [_probe_one(values[0])]
            else:
                from concurrent.futures import ThreadPoolExecutor

                max_workers = min(8, len(values))
                with ThreadPoolExecutor(max_workers=max_workers) as pool:
                    values = list(pool.map(_probe_one, values))
        return values

    def runtime(self, runtime_id: str) -> Optional[ApiRuntime]:
        with self._catalogue_lock:
            return self._runtimes.get(runtime_id)

    @property
    def default_runtime_id(self) -> str:
        with self._catalogue_lock:
            return self._default_runtime_id

    def models(self, *, include_unrunnable: bool = False) -> List[ApiModel]:
        with self._catalogue_lock:
            values = list(self._models.values())
        if not include_unrunnable:
            values = [model for model in values if model.runnable]
        return sorted(values, key=lambda model: (model.name.casefold(), model.id))

    def model(self, model_id: str) -> Optional[ApiModel]:
        with self._catalogue_lock:
            return self._models.get(model_id)

    def status(self) -> Dict[str, Any]:
        with self._state_lock:
            ready = bool(
                self._active_model_id
                and self._backend_url
                and not self._loading_model_id
            )
            state = (
                "loading" if self._loading_model_id else "ready" if ready else "idle"
            )
            managed_by = (
                self._loading_origin
                if self._loading_model_id
                else self._active_origin if ready else ""
            ) or None
            detail = dict(self._active_detail) if ready else {}
            payload: Dict[str, Any] = {
                "status": state,
                "managed_by": managed_by,
                "active_model": self._active_model_id or None,
                "loading_model": self._loading_model_id or None,
                "active_since": self._active_since or None,
                "inflight_requests": self._inflight_requests,
                "endpoint": self.base_url,
                "ready": ready,
                "backend_url": (self._backend_url or None) if ready else None,
                "alias": (self._backend_alias or None) if ready else None,
                "backend_api_key": self._backend_api_key if ready else None,
                "active_runtime": (self._active_runtime_id or None) if ready else None,
                "default_runtime_id": self.default_runtime_id or None,
                "pid": None,
                "log_path": None,
                "runtime": None,
                "model": None,
                "launch": None,
                "memory": None,
                "devices": None,
                "env": None,
                "command_line": None,
            }
            for key in (
                "pid",
                "log_path",
                "runtime",
                "model",
                "launch",
                "memory",
                "devices",
                "env",
                "command_line",
            ):
                if key in detail:
                    payload[key] = detail[key]
            return payload

    def clear_active(
        self, model_id: Optional[str] = None, only_origin: Optional[str] = None
    ) -> None:
        with self._state_lock:
            if only_origin and (
                (self._loading_origin or self._active_origin) != only_origin
            ):
                return
            if model_id:
                owned_ids = {
                    value
                    for value in (self._active_model_id, self._loading_model_id)
                    if value
                }
                if owned_ids and model_id not in owned_ids:
                    return
            self._active_model_id = ""
            self._loading_model_id = ""
            self._active_origin = ""
            self._loading_origin = ""
            self._active_runtime_id = ""
            self._backend_url = ""
            self._backend_alias = ""
            self._backend_api_key = None
            self._active_detail = {}
            self._active_since = 0.0

    def sync_external_server(
        self,
        *,
        model_id: str,
        alias: str = "",
        backend_url: str = "",
        backend_api_key: Optional[str] = None,
        runtime_id: str = "",
        detail: Optional[Dict[str, Any]] = None,
        ready: bool = True,
    ) -> None:
        """Mirror a manually GUI-launched server into ``status()``.

        API-managed servers always take precedence so a background GUI status
        sync cannot overwrite an active or loading Control API session.
        """
        with self._state_lock:
            if self._loading_origin == "api" or (
                self._active_origin == "api"
                and self._active_model_id
                and self._backend_url
            ):
                return
            safe_detail = _json_safe(detail or {})
            if not isinstance(safe_detail, dict):
                safe_detail = {}
            changed_target = (
                self._active_model_id != model_id
                or self._loading_model_id != model_id
                or self._backend_url != backend_url
            )
            self._active_origin = "manual" if ready else ""
            self._loading_origin = "" if ready else "manual"
            self._active_model_id = model_id if ready else ""
            self._loading_model_id = "" if ready else model_id
            self._active_runtime_id = runtime_id or self.default_runtime_id
            self._backend_url = backend_url
            self._backend_alias = alias or model_id
            self._backend_api_key = backend_api_key
            self._active_detail = safe_detail
            if ready:
                if changed_target or not self._active_since:
                    self._active_since = time.time()
            else:
                self._active_since = 0.0

    def clear_external(self, backend_url: Optional[str] = None) -> None:
        """Clear manual server status without touching API-managed servers."""
        with self._state_lock:
            if self._active_origin != "manual" and self._loading_origin != "manual":
                return
            if backend_url and self._backend_url and self._backend_url != backend_url:
                return
            self.clear_active()

    def _runnable_model(self, model_id: str) -> ApiModel:
        model = self.model(model_id)
        if model is None:
            raise ControlApiError(
                f"Unknown AutoTuner model ID: {model_id}",
                status=404,
                code="model_not_found",
            )
        if not model.runnable:
            raise ControlApiError(
                model.unavailable_reason or f"Model {model_id} cannot run as a server.",
                status=409,
                code="model_not_runnable",
            )
        return model

    def _validated_runtime_id(self, runtime_id: Any) -> str:
        if runtime_id is None:
            return ""
        if not isinstance(runtime_id, str):
            raise ControlApiError(
                "runtime_id must be a string.", status=400, code="invalid_request"
            )
        value = runtime_id.strip()
        if not value:
            return ""
        with self._catalogue_lock:
            known = self._runtimes.get(value)
            catalogue_published = bool(self._runtimes)
        if catalogue_published and known is None:
            raise ControlApiError(
                f"Unknown llama-server runtime ID: {value}. "
                "Read GET /api/v1/runtimes for the selectable builds.",
                status=409,
                code="runtime_unavailable",
            )
        if known is not None and not known.available:
            raise ControlApiError(
                known.unavailable_reason or f"Runtime {value} is not available.",
                status=409,
                code="runtime_unavailable",
            )
        return value

    @staticmethod
    def _validated_timeout(timeout_s: Any, default: float) -> float:
        if timeout_s is None:
            return float(default)
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
            raise ControlApiError(
                "timeout_s must be a number of seconds.",
                status=400,
                code="invalid_request",
            )
        value = float(timeout_s)
        if value != value or value <= 0:  # NaN or non-positive
            raise ControlApiError(
                "timeout_s must be a positive number of seconds.",
                status=400,
                code="invalid_request",
            )
        return min(_MAX_SWITCH_TIMEOUT_S, max(_MIN_SWITCH_TIMEOUT_S, value))

    def ensure_model(
        self,
        model_id: str,
        *,
        runtime_id: Any = None,
        timeout_s: Any = None,
        settings: Optional[Dict[str, Any]] = None,
        force_restart: bool = False,
    ) -> Dict[str, Any]:
        model = self._runnable_model(model_id)
        runtime = self._validated_runtime_id(runtime_id)
        timeout = self._validated_timeout(timeout_s, self.switch_timeout_s)
        if settings is not None and not isinstance(settings, dict):
            raise ControlApiError(
                "settings must be a JSON object.",
                status=400,
                code="invalid_request",
            )
        if not isinstance(force_restart, bool):
            raise ControlApiError(
                "force_restart must be a boolean.",
                status=400,
                code="invalid_request",
            )
        clean_settings = dict(settings) if settings else None
        with self._switch_lock:
            return self._ensure_model_locked(
                model_id,
                model,
                runtime_id=runtime,
                timeout_s=timeout,
                settings=clean_settings,
                force_restart=force_restart,
            )

    def _ensure_model_locked(
        self,
        model_id: str,
        model: ApiModel,
        *,
        runtime_id: str = "",
        timeout_s: Optional[float] = None,
        settings: Optional[Dict[str, Any]] = None,
        force_restart: bool = False,
    ) -> Dict[str, Any]:
        timeout = float(timeout_s) if timeout_s is not None else self.switch_timeout_s
        must_restart = bool(force_restart or settings)
        with self._state_lock:
            if (
                not must_restart
                and self._active_model_id == model_id
                and self._backend_url
                and not self._loading_model_id
                and (not runtime_id or runtime_id == self._active_runtime_id)
            ):
                return self.status()
            if self._inflight_requests:
                raise ControlApiError(
                    "The active model has in-flight requests; retry the model switch "
                    "after they finish.",
                    status=409,
                    code="model_busy",
                )
            # Snapshot the serving model: a rejection that never touched the
            # backend restores it below.
            previous = (
                self._active_model_id,
                self._active_origin,
                self._active_runtime_id,
                self._backend_url,
                self._backend_alias,
                self._backend_api_key,
                self._active_detail,
                self._active_since,
            )
            self._active_model_id = ""
            self._active_origin = ""
            self._active_runtime_id = ""
            self._backend_url = ""
            self._backend_alias = ""
            self._backend_api_key = None
            self._active_detail = {}
            self._active_since = 0.0
            self._loading_model_id = model_id
            self._loading_origin = "api"
        self._log(
            f"switch requested: {model_id}"
            + (f" on runtime {runtime_id}" if runtime_id else "")
        )
        try:
            cb_options: Dict[str, Any] = {
                "runtime_id": runtime_id,
                "timeout_s": timeout,
            }
            if settings:
                cb_options["settings"] = dict(settings)
            if must_restart:
                cb_options["force_restart"] = True
            result = self._switch_callback(model_id, timeout, cb_options)
            backend_url = _validated_backend_url(str(result.get("backend_url", "")))
            alias = str(result.get("alias", "") or model.name)
            backend_api_key = result.get("backend_api_key")
            if backend_api_key is not None and not isinstance(backend_api_key, str):
                raise ControlApiError(
                    "AutoTuner returned an invalid backend API key.",
                    status=500,
                    code="invalid_backend",
                )
            detail = _json_safe(result.get("detail") or {})
            if not isinstance(detail, dict):
                detail = {}
            runtime_info = detail.get("runtime")
            active_runtime = ""
            if isinstance(runtime_info, dict):
                active_runtime = str(runtime_info.get("id") or "")
            if not active_runtime:
                active_runtime = runtime_id or self.default_runtime_id
            with self._state_lock:
                self._active_model_id = model_id
                self._loading_model_id = ""
                self._active_origin = "api"
                self._loading_origin = ""
                self._active_runtime_id = active_runtime
                self._backend_url = backend_url
                self._backend_alias = alias
                self._backend_api_key = backend_api_key
                self._active_detail = detail
                self._active_since = time.time()
            self._log(f"model ready: {model_id} -> {backend_url}")
            return self.status()
        except Exception as exc:
            with self._state_lock:
                restore = (
                    isinstance(exc, ControlApiError)
                    and exc.backend_untouched
                    and bool(previous[0])
                    and not self._active_model_id
                    # clear_active() during the attempt means the GUI stopped
                    # the old server after all; keep the cleared state then.
                    and self._loading_model_id == model_id
                )
                self._loading_model_id = ""
                self._loading_origin = ""
                if restore:
                    (
                        self._active_model_id,
                        self._active_origin,
                        self._active_runtime_id,
                        self._backend_url,
                        self._backend_alias,
                        self._backend_api_key,
                        self._active_detail,
                        self._active_since,
                    ) = previous
            if isinstance(exc, ControlApiError) and exc.backend_untouched:
                self._log(
                    f"switch to {model_id} rejected before touching the backend "
                    f"({exc.code}); the previous model stays active"
                )
            raise

    def acquire_proxy_lease(self, model_id: str = "") -> ProxyLease:
        """Atomically select/snapshot a backend and block conflicting switches."""
        model = self._runnable_model(model_id) if model_id else None
        with self._switch_lock:
            if model is not None:
                self._ensure_model_locked(model_id, model)
            with self._state_lock:
                if not self._active_model_id or not self._backend_url:
                    raise ControlApiError(
                        "No AutoTuner model is active. Include a model ID in the request "
                        "or call /api/v1/switch first.",
                        status=409,
                        code="no_active_model",
                    )
                self._inflight_requests += 1
                return ProxyLease(
                    backend_url=self._backend_url,
                    alias=self._backend_alias,
                    backend_api_key=self._backend_api_key,
                    model_id=self._active_model_id,
                    _api=self,
                )

    def _release_proxy_lease(self) -> None:
        with self._state_lock:
            self._inflight_requests = max(0, self._inflight_requests - 1)

    def get_model_settings(
        self, model_id: str = "", options: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self._get_settings_callback is None:
            raise ControlApiError(
                "Reading model settings through the control API is unavailable.",
                status=501,
                code="settings_unavailable",
            )
        target_id = str(model_id or "").strip()
        if target_id and self.model(target_id) is None:
            raise ControlApiError(
                f"Unknown AutoTuner model ID: {target_id}",
                status=404,
                code="model_not_found",
            )
        opts = dict(options or {})
        if opts.get("runtime_id"):
            opts["runtime_id"] = self._validated_runtime_id(opts["runtime_id"])
        data = _json_safe(self._get_settings_callback(target_id, opts))
        if not isinstance(data, dict):
            raise ControlApiError(
                "AutoTuner returned an invalid settings snapshot.",
                status=500,
                code="internal_error",
            )
        return data

    def update_model_settings(
        self, model_id: str = "", payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self._update_settings_callback is None:
            raise ControlApiError(
                "Updating model settings through the control API is unavailable.",
                status=501,
                code="settings_unavailable",
            )
        if payload is not None and not isinstance(payload, dict):
            raise ControlApiError(
                "Request body must be a JSON object.",
                status=400,
                code="invalid_request",
            )
        body = dict(payload or {})
        target_id = str(model_id or body.get("model_id") or body.get("model") or "").strip()
        if target_id and self.model(target_id) is None:
            raise ControlApiError(
                f"Unknown AutoTuner model ID: {target_id}",
                status=404,
                code="model_not_found",
            )
        restart = body.pop("restart", body.pop("apply_if_active", False))
        if not isinstance(restart, bool):
            raise ControlApiError(
                "restart must be a boolean.",
                status=400,
                code="invalid_request",
            )
        timeout_s = body.pop("timeout_s", None)
        runtime_id = body.get("runtime_id", body.get("runtime"))
        if runtime_id is not None:
            body["runtime_id"] = self._validated_runtime_id(runtime_id)
        data = _json_safe(self._update_settings_callback(target_id, body))
        if not isinstance(data, dict):
            raise ControlApiError(
                "AutoTuner returned an invalid settings response.",
                status=500,
                code="internal_error",
            )
        resolved_id = str(data.get("model_id") or target_id or "")
        if restart and resolved_id:
            with self._state_lock:
                is_active = bool(
                    self._active_model_id == resolved_id
                    and self._backend_url
                    and not self._loading_model_id
                )
                is_manual = is_active and self._active_origin == "manual"
            if is_active and not is_manual:
                data["restarted"] = True
                data["status"] = self.ensure_model(
                    resolved_id,
                    runtime_id=body.get("runtime_id"),
                    timeout_s=timeout_s,
                    force_restart=True,
                )
            else:
                data["restarted"] = False
                if is_manual:
                    data["restart_skipped_reason"] = "manual_server_protected"
        return data

    def reset_model_settings(
        self, model_id: str = "", payload: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        if self._reset_settings_callback is None:
            raise ControlApiError(
                "Resetting model settings through the control API is unavailable.",
                status=501,
                code="settings_unavailable",
            )
        if payload is not None and not isinstance(payload, dict):
            raise ControlApiError(
                "Request body must be a JSON object.",
                status=400,
                code="invalid_request",
            )
        body = dict(payload or {})
        target_id = str(model_id or body.get("model_id") or body.get("model") or "").strip()
        if target_id and self.model(target_id) is None:
            raise ControlApiError(
                f"Unknown AutoTuner model ID: {target_id}",
                status=404,
                code="model_not_found",
            )
        restart = body.pop("restart", body.pop("apply_if_active", False))
        if not isinstance(restart, bool):
            raise ControlApiError(
                "restart must be a boolean.",
                status=400,
                code="invalid_request",
            )
        timeout_s = body.pop("timeout_s", None)
        data = _json_safe(self._reset_settings_callback(target_id, body))
        if not isinstance(data, dict):
            raise ControlApiError(
                "AutoTuner returned an invalid settings response.",
                status=500,
                code="internal_error",
            )
        resolved_id = str(data.get("model_id") or target_id or "")
        if restart and resolved_id:
            with self._state_lock:
                is_active = bool(
                    self._active_model_id == resolved_id
                    and self._backend_url
                    and not self._loading_model_id
                )
                is_manual = is_active and self._active_origin == "manual"
            if is_active and not is_manual:
                data["restarted"] = True
                data["status"] = self.ensure_model(
                    resolved_id,
                    runtime_id=body.get("runtime_id"),
                    timeout_s=timeout_s,
                    force_restart=True,
                )
            else:
                data["restarted"] = False
                if is_manual:
                    data["restart_skipped_reason"] = "manual_server_protected"
        return data

    def _active_backend_snapshot(self) -> Tuple[str, str, Optional[str]]:
        with self._state_lock:
            ready = bool(
                self._active_model_id
                and self._backend_url
                and not self._loading_model_id
            )
            if not ready:
                raise ControlApiError(
                    "No active model is running.",
                    status=409,
                    code="no_active_model",
                    backend_untouched=True,
                )
            return (
                self._active_model_id,
                self._backend_url,
                self._backend_api_key,
            )

    def _backend_lora_request(
        self,
        backend_url: str,
        backend_api_key: Optional[str],
        method: str,
        body: Optional[bytes] = None,
        timeout_s: float = 10.0,
    ) -> Tuple[int, Any]:
        parts = urlsplit(_validated_backend_url(backend_url))
        headers: Dict[str, str] = {"Accept": "application/json"}
        if backend_api_key:
            headers["Authorization"] = f"Bearer {backend_api_key}"
        if body is not None:
            headers["Content-Type"] = "application/json"
            headers["Content-Length"] = str(len(body))
        conn = http.client.HTTPConnection(
            parts.hostname, parts.port or 80, timeout=timeout_s
        )
        try:
            conn.request(method, "/lora-adapters", body=body, headers=headers)
            resp = conn.getresponse()
            raw = resp.read(_CONTROL_BODY_LIMIT + 1)
            status = int(resp.status)
        except OSError as exc:
            raise ControlApiError(
                f"Backend /lora-adapters request failed: {exc}",
                status=502,
                code="backend_unreachable",
                backend_untouched=True,
            ) from exc
        finally:
            try:
                conn.close()
            except Exception:
                pass
        if len(raw) > _CONTROL_BODY_LIMIT:
            raise ControlApiError(
                "Backend /lora-adapters response exceeded size limit.",
                status=502,
                code="backend_invalid_response",
                backend_untouched=True,
            )
        text = raw.decode("utf-8", errors="replace").strip()
        if not text:
            return status, None
        try:
            return status, json.loads(text)
        except json.JSONDecodeError:
            return status, text

    @staticmethod
    def _normalise_live_lora_list(raw: Any) -> List[Dict[str, Any]]:
        if not isinstance(raw, list):
            return []
        enriched: List[Dict[str, Any]] = []
        for idx, item in enumerate(raw):
            if not isinstance(item, dict):
                continue
            try:
                aid = int(item.get("id", idx))
            except (TypeError, ValueError):
                aid = idx
            path_str = str(item.get("path") or "")
            try:
                scale = float(item.get("scale", 0.0))
            except (TypeError, ValueError):
                scale = 0.0
            if not math.isfinite(scale):
                scale = 0.0
            filename = Path(path_str).name if path_str else f"adapter-{aid}"
            stem = Path(path_str).stem if path_str else f"adapter-{aid}"
            enriched.append(
                {
                    "id": aid,
                    "path": path_str,
                    "filename": filename,
                    "name": stem,
                    "scale": round(scale, 4),
                    "active": abs(scale) > 1e-9,
                }
            )
        return enriched

    def _sync_live_loras_into_detail(self, adapters: List[Dict[str, Any]]) -> None:
        with self._state_lock:
            if isinstance(self._active_detail, dict):
                model_d = self._active_detail.get("model")
                if isinstance(model_d, dict):
                    model_d["lora_adapters"] = [dict(a) for a in adapters]
                launch_d = self._active_detail.get("launch")
                if isinstance(launch_d, dict):
                    launch_d["lora_adapters"] = [dict(a) for a in adapters]
        if self._lora_updated_callback is not None:
            try:
                self._lora_updated_callback([dict(a) for a in adapters])
            except Exception:
                pass

    def get_lora_adapters(self) -> Dict[str, Any]:
        """Query live LoRA adapters on the currently running llama-server."""
        model_id, backend_url, api_key = self._active_backend_snapshot()
        status, payload = self._backend_lora_request(backend_url, api_key, "GET")
        if status == 404 or status == 501:
            raise ControlApiError(
                "Active llama-server build does not expose /lora-adapters.",
                status=501,
                code="lora_unsupported",
                backend_untouched=True,
            )
        if status >= 400:
            raise ControlApiError(
                f"Backend returned HTTP {status} for GET /lora-adapters.",
                status=502,
                code="backend_error",
                backend_untouched=True,
            )
        adapters = self._normalise_live_lora_list(payload)
        self._sync_live_loras_into_detail(adapters)
        return {
            "model_id": model_id,
            "backend_url": backend_url,
            "adapters": adapters,
            "count": len(adapters),
            "active_count": sum(1 for a in adapters if a["active"]),
        }

    def set_lora_adapters(self, payload: Any) -> Dict[str, Any]:
        """Hot-swap LoRA adapter scales on the running llama-server without reload."""
        model_id, backend_url, api_key = self._active_backend_snapshot()
        cur_status, cur_raw = self._backend_lora_request(backend_url, api_key, "GET")
        if cur_status == 404 or cur_status == 501:
            raise ControlApiError(
                "Active llama-server build does not expose /lora-adapters.",
                status=501,
                code="lora_unsupported",
                backend_untouched=True,
            )
        if cur_status >= 400:
            raise ControlApiError(
                f"Backend returned HTTP {cur_status} for GET /lora-adapters.",
                status=502,
                code="backend_error",
                backend_untouched=True,
            )
        current = self._normalise_live_lora_list(cur_raw)
        if not current:
            raise ControlApiError(
                "No LoRA adapters were preloaded on the active model. "
                "Configure LoRA adapters in AutoTuner (with or without --lora-init-without-apply) and relaunch first.",
                status=409,
                code="no_loras_loaded",
                backend_untouched=True,
            )

        disable_all = False
        merge = False
        if isinstance(payload, list):
            requested_items = payload
        elif isinstance(payload, dict):
            disable_all = bool(payload.get("disable_all") or payload.get("reset"))
            merge = bool(payload.get("merge", False))
            raw_list = payload.get("adapters")
            if disable_all:
                requested_items = []
            elif isinstance(raw_list, list):
                requested_items = raw_list
            else:
                raise ControlApiError(
                    "Payload must be a JSON array or an object with 'adapters' or 'disable_all': true.",
                    status=400,
                    code="invalid_request",
                    backend_untouched=True,
                )
        else:
            raise ControlApiError(
                "Payload must be a JSON array or object.",
                status=400,
                code="invalid_request",
                backend_untouched=True,
            )

        by_id: Dict[int, Dict[str, Any]] = {a["id"]: a for a in current}

        def _resolve_id(item: Dict[str, Any]) -> int:
            if "id" in item and item["id"] is not None:
                raw_id = item["id"]
                if isinstance(raw_id, bool):
                    raise ControlApiError(
                        "Adapter id must be an integer.",
                        status=400,
                        code="invalid_request",
                        backend_untouched=True,
                    )
                try:
                    aid = int(raw_id)
                except (TypeError, ValueError) as exc:
                    raise ControlApiError(
                        f"Invalid adapter id: {raw_id!r}.",
                        status=400,
                        code="invalid_request",
                        backend_untouched=True,
                    ) from exc
                if aid not in by_id:
                    raise ControlApiError(
                        f"Unknown loaded LoRA adapter id: {aid}.",
                        status=404,
                        code="lora_not_found",
                        backend_untouched=True,
                    )
                return aid
            selector = str(
                item.get("path") or item.get("filename") or item.get("name") or ""
            ).strip()
            if not selector:
                raise ControlApiError(
                    "Each adapter entry must specify 'id', 'path', 'filename', or 'name'.",
                    status=400,
                    code="invalid_request",
                    backend_untouched=True,
                )
            sel_low = selector.lower()
            # Exact match on path, filename, or stem first, then unique substring match.
            for a in current:
                if sel_low in (
                    a["path"].lower(),
                    a["filename"].lower(),
                    a["name"].lower(),
                ):
                    return a["id"]
            matches = [
                a["id"]
                for a in current
                if sel_low in a["filename"].lower() or sel_low in a["name"].lower()
            ]
            if len(matches) == 1:
                return matches[0]
            if len(matches) > 1:
                raise ControlApiError(
                    f"Ambiguous LoRA selector {selector!r}; specify exact filename or id.",
                    status=400,
                    code="ambiguous_lora",
                    backend_untouched=True,
                )
            raise ControlApiError(
                f"LoRA adapter {selector!r} is not loaded on the active server.",
                status=404,
                code="lora_not_found",
                backend_untouched=True,
            )

        if disable_all:
            target_scales: Dict[int, float] = {a["id"]: 0.0 for a in current}
        else:
            target_scales = (
                {a["id"]: float(a["scale"]) for a in current}
                if merge
                else {a["id"]: 0.0 for a in current}
            )
            for item in requested_items:
                if not isinstance(item, dict):
                    raise ControlApiError(
                        "Each adapter entry must be a JSON object.",
                        status=400,
                        code="invalid_request",
                        backend_untouched=True,
                    )
                aid = _resolve_id(item)
                if item.get("enabled") is False:
                    scale = 0.0
                else:
                    raw_scale = item.get("scale", 1.0)
                    if isinstance(raw_scale, bool):
                        raise ControlApiError(
                            "Adapter scale must be a number.",
                            status=400,
                            code="invalid_request",
                            backend_untouched=True,
                        )
                    try:
                        scale = float(raw_scale)
                    except (TypeError, ValueError) as exc:
                        raise ControlApiError(
                            f"Invalid adapter scale: {raw_scale!r}.",
                            status=400,
                            code="invalid_request",
                            backend_untouched=True,
                        ) from exc
                    if not math.isfinite(scale) or scale < -10.0 or scale > 10.0:
                        raise ControlApiError(
                            "Adapter scale must be a finite number between -10.0 and 10.0.",
                            status=400,
                            code="invalid_request",
                            backend_untouched=True,
                        )
                target_scales[aid] = round(scale, 4)

        post_body = json.dumps(
            [{"id": aid, "scale": target_scales[aid]} for aid in sorted(target_scales)]
        ).encode("utf-8")
        post_status, post_resp = self._backend_lora_request(
            backend_url, api_key, "POST", body=post_body
        )
        if post_status >= 400:
            raise ControlApiError(
                f"Backend rejected POST /lora-adapters (HTTP {post_status}): {post_resp}",
                status=502,
                code="lora_apply_failed",
                backend_untouched=True,
            )
        # Re-read live scales so the response reflects llama-server's exact state.
        refreshed = self.get_lora_adapters()
        self._log(
            f"hot-swapped LoRA adapters on {model_id}: "
            f"{refreshed['active_count']}/{refreshed['count']} active"
        )
        return refreshed

    def stop_active(self, *, force: bool = False) -> Dict[str, Any]:
        if self._stop_callback is None:
            raise ControlApiError(
                "Stopping through the control API is unavailable.",
                status=501,
                code="stop_unavailable",
            )
        with self._switch_lock:
            with self._state_lock:
                if self._inflight_requests:
                    raise ControlApiError(
                        "The active model has in-flight requests; retry stop after "
                        "they finish.",
                        status=409,
                        code="model_busy",
                    )
                if (
                    self._active_origin == "manual"
                    or self._loading_origin == "manual"
                ) and not force:
                    raise ControlApiError(
                        "A manually started AutoTuner server is running; pass "
                        "force=true to stop it via Control API.",
                        status=409,
                        code="manual_server_protected",
                        backend_untouched=True,
                    )
            result = self._stop_callback(self.switch_timeout_s)
            self.clear_active()
            return result

    def authorised(self, value: Optional[str], x_api_key: Optional[str]) -> bool:
        candidate = ""
        if isinstance(value, str) and value.lower().startswith("bearer "):
            candidate = value[7:].strip()
        elif isinstance(x_api_key, str):
            candidate = x_api_key.strip()
        return bool(candidate) and hmac.compare_digest(candidate, self._token)

    def _log(self, message: str) -> None:
        if self._log_callback is not None:
            try:
                self._log_callback(f"[Control API] {message}")
            except Exception:
                pass


class _ControlRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = f"AutoTuner/{VERSION}"
    sys_version = ""

    @property
    def api(self) -> ControlApiServer:
        return self.server.api  # type: ignore[attr-defined,no-any-return]

    def log_message(self, _format: str, *_args: object) -> None:
        # Request content and query strings must never enter the application log.
        return

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Allow", "GET, POST, PUT, PATCH, OPTIONS")
        self.send_header("Content-Length", "0")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True

    def do_GET(self) -> None:  # noqa: N802
        self._dispatch()

    def do_POST(self) -> None:  # noqa: N802
        self._dispatch()

    def do_PUT(self) -> None:  # noqa: N802
        self._dispatch()

    def do_PATCH(self) -> None:  # noqa: N802
        self._dispatch()

    def _dispatch(self) -> None:
        try:
            parsed_url = urlsplit(self.path)
            route = parsed_url.path
            query = parse_qs(parsed_url.query, keep_blank_values=False)
            if route == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "autotuner-control-api",
                        "version": VERSION,
                    },
                )
                return
            if not self.api.authorised(
                self.headers.get("Authorization"), self.headers.get("X-API-Key")
            ):
                self._send_error(
                    401,
                    "A valid AutoTuner bearer token is required.",
                    "unauthorised",
                    authenticate=True,
                )
                return
            if route == "/v1/models" and self.command == "GET":
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [model.openai_dict() for model in self.api.models()],
                    },
                )
                return
            if route == "/api/v1/models" and self.command == "GET":
                self._send_json(
                    200,
                    {
                        "models": [
                            model.control_dict()
                            for model in self.api.models(include_unrunnable=True)
                        ],
                        **self.api.status(),
                    },
                )
                return
            if route == "/api/v1/status" and self.command == "GET":
                self._send_json(200, self.api.status())
                return
            if route == "/api/v1/runtimes" and self.command == "GET":
                self._send_json(
                    200,
                    {
                        "runtimes": [
                            runtime.runtime_dict()
                            for runtime in self.api.runtimes(probe=True)
                        ],
                        "default_runtime_id": self.api.default_runtime_id or None,
                        "active_runtime": self.api.status().get("active_runtime"),
                    },
                )
                return
            if route == "/api/v1/switch" and self.command == "POST":
                payload = self._read_json(_CONTROL_BODY_LIMIT)
                model_id = payload.get("model_id", payload.get("model"))
                if not isinstance(model_id, str) or not model_id:
                    raise ControlApiError(
                        "model_id must be a non-empty string.",
                        status=400,
                        code="invalid_request",
                    )
                raw_settings = payload.get("settings", payload.get("overrides"))
                force_restart = payload.get("force_restart", False)
                self._send_json(
                    200,
                    self.api.ensure_model(
                        model_id,
                        runtime_id=payload.get("runtime_id", payload.get("runtime")),
                        timeout_s=payload.get("timeout_s"),
                        settings=raw_settings,
                        force_restart=force_restart,
                    ),
                )
                return
            if route == "/api/v1/settings":
                if self.command == "GET":
                    q_model = (query.get("model_id") or query.get("model") or [""])[0]
                    q_opts: Dict[str, Any] = {}
                    for qk in ("runtime_id", "performance_target", "profile_slot"):
                        if qk in query and query[qk]:
                            q_opts[qk] = query[qk][0]
                    self._send_json(
                        200, self.api.get_model_settings(q_model, q_opts)
                    )
                    return
                if self.command in ("POST", "PUT", "PATCH"):
                    payload = self._read_json(_CONTROL_BODY_LIMIT)
                    if payload.get("reset") is True:
                        self._send_json(
                            200, self.api.reset_model_settings("", payload)
                        )
                    else:
                        self._send_json(
                            200, self.api.update_model_settings("", payload)
                        )
                    return
            if route == "/api/v1/settings/reset" and self.command == "POST":
                payload = (
                    self._read_json(_CONTROL_BODY_LIMIT)
                    if int(self.headers.get("Content-Length", "0") or 0)
                    else {}
                )
                self._send_json(200, self.api.reset_model_settings("", payload))
                return
            if route.startswith("/api/v1/models/"):
                tail = route[len("/api/v1/models/") :]
                parts = [p for p in tail.split("/") if p]
                if len(parts) == 2 and parts[1] == "settings":
                    mid = unquote(parts[0])
                    if self.command == "GET":
                        q_opts = {}
                        for qk in ("runtime_id", "performance_target", "profile_slot"):
                            if qk in query and query[qk]:
                                q_opts[qk] = query[qk][0]
                        self._send_json(
                            200, self.api.get_model_settings(mid, q_opts)
                        )
                        return
                    if self.command in ("POST", "PUT", "PATCH"):
                        payload = self._read_json(_CONTROL_BODY_LIMIT)
                        if payload.get("reset") is True:
                            self._send_json(
                                200, self.api.reset_model_settings(mid, payload)
                            )
                        else:
                            self._send_json(
                                200, self.api.update_model_settings(mid, payload)
                            )
                        return
                if (
                    len(parts) == 3
                    and parts[1] == "settings"
                    and parts[2] == "reset"
                    and self.command == "POST"
                ):
                    mid = unquote(parts[0])
                    payload = (
                        self._read_json(_CONTROL_BODY_LIMIT)
                        if int(self.headers.get("Content-Length", "0") or 0)
                        else {}
                    )
                    self._send_json(200, self.api.reset_model_settings(mid, payload))
                    return
            if route == "/api/v1/lora-adapters":
                if self.command == "GET":
                    self._send_json(200, self.api.get_lora_adapters())
                    return
                if self.command in ("POST", "PUT", "PATCH"):
                    payload_any = self._read_json_any(_CONTROL_BODY_LIMIT)
                    self._send_json(200, self.api.set_lora_adapters(payload_any))
                    return
            if route == "/api/v1/stop" and self.command == "POST":
                body: Dict[str, Any] = {}
                if int(self.headers.get("Content-Length", "0") or 0):
                    body = self._read_json(_CONTROL_BODY_LIMIT)
                force = bool(body.get("force", False)) if body else False
                self._send_json(200, self.api.stop_active(force=force))
                return
            if route.startswith("/v1/"):
                self._proxy_openai_request()
                return
            self._send_error(404, "Endpoint not found.", "not_found")
        except ControlApiError as exc:
            self._send_error(exc.status, str(exc), exc.code)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as exc:
            self.api._log(f"request failed: {type(exc).__name__}: {exc}")
            self._send_error(500, "Internal control API error.", "internal_error")

    def _read_body(self, limit: int) -> bytes:
        if self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            raise ControlApiError(
                "Transfer-Encoding request bodies are not supported.",
                status=400,
                code="invalid_request",
            )
        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            return b""
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise ControlApiError(
                "Invalid Content-Length.", status=400, code="invalid_request"
            ) from exc
        if length < 0 or length > limit:
            raise ControlApiError(
                "Request body is too large.", status=413, code="request_too_large"
            )
        return self.rfile.read(length)

    def _read_json_any(self, limit: int) -> Any:
        body = self._read_body(limit)
        try:
            return json.loads(body.decode("utf-8") if body else "{}")
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ControlApiError(
                "Request body must be valid UTF-8 JSON.",
                status=400,
                code="invalid_json",
            ) from exc

    def _read_json(self, limit: int) -> Dict[str, Any]:
        body = self._read_body(limit)
        try:
            payload = json.loads(body.decode("utf-8") if body else "{}")
        except (UnicodeError, json.JSONDecodeError) as exc:
            raise ControlApiError(
                "Request body must be valid UTF-8 JSON.",
                status=400,
                code="invalid_json",
            ) from exc
        if not isinstance(payload, dict):
            raise ControlApiError(
                "JSON request body must be an object.",
                status=400,
                code="invalid_request",
            )
        return payload

    def _proxy_openai_request(self) -> None:
        body = self._read_body(_PROXY_BODY_LIMIT)
        content_type = self.headers.get("Content-Type", "")
        requested_model = ""
        payload: Optional[Dict[str, Any]] = None
        if body and "json" in content_type.casefold():
            try:
                parsed = json.loads(body.decode("utf-8"))
            except (UnicodeError, json.JSONDecodeError) as exc:
                raise ControlApiError(
                    "OpenAI request body must be valid UTF-8 JSON.",
                    status=400,
                    code="invalid_json",
                ) from exc
            if not isinstance(parsed, dict):
                raise ControlApiError(
                    "OpenAI request body must be a JSON object.",
                    status=400,
                    code="invalid_request",
                )
            payload = parsed
            value = payload.get("model")
            if value is not None and not isinstance(value, str):
                raise ControlApiError(
                    "model must be a string.", status=400, code="invalid_request"
                )
            requested_model = value or ""

        lease = self.api.acquire_proxy_lease(requested_model)
        connection: Optional[http.client.HTTPConnection] = None
        try:
            if payload is not None:
                # llama-server knows the launch alias, while external clients use
                # AutoTuner's stable catalogue ID. Never forward a path-like ID.
                payload["model"] = lease.alias
                body = json.dumps(
                    payload, ensure_ascii=False, separators=(",", ":")
                ).encode("utf-8")

            target = urlsplit(lease.backend_url)
            connection = http.client.HTTPConnection(
                target.hostname,
                target.port,
                timeout=_UPSTREAM_TIMEOUT_S,
            )
            upstream_headers: Dict[str, str] = {}
            for key, value in self.headers.items():
                lower = key.casefold()
                if lower in _HOP_BY_HOP_HEADERS or lower in {
                    "host",
                    "content-length",
                    "authorization",
                    "x-api-key",
                }:
                    continue
                upstream_headers[key] = value
            upstream_headers["Content-Length"] = str(len(body))
            upstream_headers["Connection"] = "close"
            if lease.backend_api_key:
                upstream_headers["Authorization"] = f"Bearer {lease.backend_api_key}"

            upstream_path = self.path
            if target.path and target.path != "/":
                upstream_path = target.path.rstrip("/") + "/" + self.path.lstrip("/")
            response_started = False
            try:
                connection.request(
                    self.command, upstream_path, body=body, headers=upstream_headers
                )
                response = connection.getresponse()
                self.send_response(response.status, response.reason)
                for key, value in response.getheaders():
                    lower = key.casefold()
                    if lower in _HOP_BY_HOP_HEADERS or lower in {
                        "content-length",
                        "server",
                        "date",
                    }:
                        continue
                    self.send_header(key, value)
                # Upstream may be SSE/chunked or ordinary JSON. Closing the
                # client connection after streaming makes EOF the delimiter.
                self.send_header("Connection", "close")
                self.end_headers()
                response_started = True
                self.close_connection = True
                while True:
                    # ``read(amt)`` may wait for *amt* bytes across many HTTP
                    # chunks. ``read1`` forwards each available SSE chunk.
                    block = response.read1(_COPY_BUFFER)
                    if not block:
                        break
                    self.wfile.write(block)
                    self.wfile.flush()
            except (OSError, http.client.HTTPException) as exc:
                # OSError covers timeouts, refused, reset and aborted
                # backend connections (a dying llama-server); without a
                # started response the client gets a retryable 502.
                if response_started:
                    self.close_connection = True
                    return
                raise ControlApiError(
                    f"The active llama server is unavailable: {exc}",
                    status=502,
                    code="backend_unavailable",
                ) from exc
        finally:
            if connection is not None:
                connection.close()
            lease.release()

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_error(
        self,
        status: int,
        message: str,
        code: str,
        *,
        authenticate: bool = False,
    ) -> None:
        body = json.dumps(
            {
                "error": {
                    "message": message,
                    "type": "autotuner_control_error",
                    "code": code,
                }
            },
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode("utf-8")
        self.send_response(status)
        if authenticate:
            self.send_header("WWW-Authenticate", 'Bearer realm="AutoTuner"')
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass


def _validated_loopback_host(host: str) -> str:
    value = str(host or "").strip()
    try:
        address = ipaddress.ip_address(value)
    except ValueError:
        if value.casefold() == "localhost":
            return "127.0.0.1"
        raise ValueError("control API host must be a loopback address") from None
    if not address.is_loopback:
        raise ValueError("control API host must be a loopback address")
    return address.compressed


def _validated_backend_url(value: str) -> str:
    parsed: SplitResult = urlsplit(value)
    if (
        parsed.scheme != "http"
        or not parsed.hostname
        or parsed.query
        or parsed.fragment
    ):
        raise ControlApiError(
            "AutoTuner returned an invalid llama-server URL.",
            status=500,
            code="invalid_backend",
        )
    try:
        address = ipaddress.ip_address(parsed.hostname)
    except ValueError:
        if parsed.hostname.casefold() != "localhost":
            raise ControlApiError(
                "The llama-server proxy target must be loopback-only.",
                status=500,
                code="invalid_backend",
            ) from None
    else:
        if not address.is_loopback:
            raise ControlApiError(
                "The llama-server proxy target must be loopback-only.",
                status=500,
                code="invalid_backend",
            )
    try:
        port = parsed.port
    except ValueError as exc:
        raise ControlApiError(
            "AutoTuner returned an invalid llama-server port.",
            status=500,
            code="invalid_backend",
        ) from exc
    if port is None:
        raise ControlApiError(
            "AutoTuner returned a llama-server URL without a port.",
            status=500,
            code="invalid_backend",
        )
    host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
    return f"http://{host}:{port}{parsed.path.rstrip('/')}"


def _json_safe(value: Any, _depth: int = 0) -> Any:
    """Coerce a GUI-provided snapshot into plain JSON-serialisable values."""
    if _depth > 8:
        return None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if value != value else value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): _json_safe(item, _depth + 1) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(item, _depth + 1) for item in value]
    return str(value)


def discovery_payload(
    *,
    enabled: bool,
    port: int,
    token: str = "",
    version: str = VERSION,
    pid: Optional[int] = None,
    started_at: str = "",
    host: str = "127.0.0.1",
) -> Dict[str, Any]:
    """Build the small client-discovery document written next to the settings.

    External clients (Pi, the Supercalc benchmark) read this file instead of
    parsing the potentially very large ``autotuner_settings.json``. The token
    is only present while the gateway is enabled.
    """
    port_value = int(port)
    payload: Dict[str, Any] = {
        "schema": DISCOVERY_SCHEMA,
        "enabled": bool(enabled),
        "base_url": f"http://{host}:{port_value}",
        "port": port_value,
        "version": str(version),
        "pid": int(pid) if pid else None,
        "started_at": str(started_at or ""),
    }
    if enabled and token:
        payload["token"] = str(token)
    return payload


def write_discovery_file(path: Path, payload: Dict[str, Any]) -> bool:
    """Atomically write *payload* to *path* with owner-only permissions."""
    target = Path(path)
    tmp: Optional[Path] = None
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
        )
        tmp = Path(tmp_name)
        try:
            os.fchmod(fd, 0o600)
        except (AttributeError, OSError):
            # Windows has no POSIX mode bits; the per-user profile directory
            # already restricts access to the owner.
            pass
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
        os.replace(tmp, target)
        tmp = None
        return True
    except (OSError, TypeError, ValueError):
        return False
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass


def read_discovery_file(path: Path) -> Dict[str, Any]:
    """Return the discovery document, or an empty dict when absent/invalid."""
    try:
        target = Path(path)
        if target.stat().st_size > 64 * 1024:
            return {}
        payload = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError, ValueError):
        return {}
    return payload if isinstance(payload, dict) else {}
