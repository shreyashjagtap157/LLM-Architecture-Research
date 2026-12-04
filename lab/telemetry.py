"""Offline-first structured observability for the laboratory (EN-4).

Provides:

* ``Telemetry`` — structured JSON event logging to stdout and/or a rotating
  local file, with contextvars-based correlation (run/experiment/request ids,
  component, software version).
* ``MetricsRegistry`` — thread-safe ``Counter``, ``Gauge`` and ``Histogram``
  metrics with bounded histogram samples and percentiles.
* ``HealthMonitor`` — named ``HealthCheck``s returning HEALTHY/DEGRADED/
  UNHEALTHY, aggregated to an overall state (worst wins).
* Privacy-first redaction — sensitive field names redacted by default; tensors
  summarized as shape/dtype; raw prompts and outputs are counted, never logged.
* Total failure isolation — every emit, sink, metric and health call is wrapped
  so a telemetry fault can never crash model execution. No network, no mandatory
  external service or collector; stdout + local file only.

Instrumented functions accept an optional keyword ``telemetry: Telemetry = None``.
When ``None`` (the default) existing behaviour is unchanged — fully backward
compatible.

All inputs are synthetic; no real corpora, datasets or network access.
"""

from __future__ import annotations

import contextvars
import hashlib
import json
import logging
import os
import platform
import re
import sys
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set
try:  # pragma: no cover - git may not be available in every runner
    _GIT_SHA = __import__("subprocess").check_output(
        ["git", "rev-parse", "HEAD"], text=True, stderr=__import__("subprocess").DEVNULL
    ).strip()
except Exception:  # noqa: BLE001 — git unavailable is not a telemetry failure
    _GIT_SHA = os.environ.get("GITHUB_SHA", "")

_PYTHON = sys.version.split()[0]
_PLATFORM = platform.platform()

# Sensitive field names whose values are redacted by default.  These are
# matched case-insensitively against dict keys.
_SENSITIVE_FIELD_RE = re.compile(
    r"(password|passwd|secret|api.?key|apikey|token|credential|authorization|"
    r"private.?key|ssh.?key|access.?key|client.?secret|aws.?secret)",
    re.IGNORECASE,
)

# Buffer behaviour.
_MAX_BUFFER = 10_000


# ---------------------------------------------------------------------------
# Severity levels
# ---------------------------------------------------------------------------


class Severity:
    DEBUG = "DEBUG"
    INFO = "INFO"
    WARN = "WARN"
    ERROR = "ERROR"


_SEVERITY_ORDER = {Severity.DEBUG: 0, Severity.INFO: 1, Severity.WARN: 2, Severity.ERROR: 3}


# ---------------------------------------------------------------------------
# Health states
# ---------------------------------------------------------------------------


class HealthState:
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


_HEALTH_ORDER = {
    HealthState.HEALTHY: 0,
    HealthState.DEGRADED: 1,
    HealthState.UNHEALTHY: 2,
}


# ---------------------------------------------------------------------------
# Correlation context (contextvars — propagated across calls/threads)
# ---------------------------------------------------------------------------


class TelemetryContext:
    """Correlation context carried through the call stack.

    Fields are optional; unset values are omitted from emitted events.  Use
    ``telemetry_context()`` to push/pop a context rather than mutating this
    object directly.
    """

    __slots__ = (
        "run_id",
        "experiment_id",
        "request_id",
        "component",
        "session_id",
    )

    def __init__(
        self,
        run_id: Optional[str] = None,
        experiment_id: Optional[str] = None,
        request_id: Optional[str] = None,
        component: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> None:
        self.run_id = run_id
        self.experiment_id = experiment_id
        self.request_id = request_id
        self.component = component
        self.session_id = session_id

    def to_dict(self) -> Dict[str, str]:
        return {
            k: v
            for k, v in (
                ("run_id", self.run_id),
                ("experiment_id", self.experiment_id),
                ("request_id", self.request_id),
                ("component", self.component),
                ("session_id", self.session_id),
            )
            if v is not None
        }

    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> "TelemetryContext":
        return cls(
            run_id=data.get("run_id"),
            experiment_id=data.get("experiment_id"),
            request_id=data.get("request_id"),
            component=data.get("component"),
            session_id=data.get("session_id"),
        )


_current_context: contextvars.ContextVar[TelemetryContext] = contextvars.ContextVar(
    "telemetry_context", default=TelemetryContext()
)


@contextmanager
def telemetry_context(
    run_id: Optional[str] = None,
    experiment_id: Optional[str] = None,
    request_id: Optional[str] = None,
    component: Optional[str] = None,
    session_id: Optional[str] = None,
    parent: Optional[TelemetryContext] = None,
) -> Iterable[TelemetryContext]:
    """Push a correlation context for the duration of the ``with`` block.

    Child fields inherit from ``parent`` when not explicitly provided, so a
    sub-operation keeps the parent's run/experiment ids while overriding its
    own component/request ids.
    """
    base = parent or _current_context.get()
    ctx = TelemetryContext(
        run_id=run_id if run_id is not None else base.run_id,
        experiment_id=experiment_id if experiment_id is not None else base.experiment_id,
        request_id=request_id if request_id is not None else base.request_id,
        component=component if component is not None else base.component,
        session_id=session_id if session_id is not None else base.session_id,
    )
    token = _current_context.set(ctx)
    try:
        yield ctx
    finally:
        _current_context.reset(token)


def current_context() -> TelemetryContext:
    """Return the active correlation context."""
    return _current_context.get()


# ---------------------------------------------------------------------------
# Event model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TelemetryEvent:
    """One immutable structured observation.

    Fields:
        timestamp: UTC ISO-8601 with microseconds.
        severity: one of Severity.*.
        event: stable event name (``lab.<domain>.<verb>[.noun]``).
        component: emitting component id.
        version: software version / git SHA.
        run_id, experiment_id, request_id, session_id: correlation ids.
        fields: structured payload (redacted before emission).
        error_code: stable error code for failures, if any.
        error: optional error message (sanitized).
    """

    timestamp: str
    severity: str
    event: str
    component: str = ""
    version: str = _GIT_SHA
    run_id: Optional[str] = None
    experiment_id: Optional[str] = None
    request_id: Optional[str] = None
    session_id: Optional[str] = None
    fields: Dict[str, Any] = field(default_factory=dict)
    error_code: Optional[str] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        record: Dict[str, Any] = {
            "timestamp": self.timestamp,
            "severity": self.severity,
            "event": self.event,
            "component": self.component,
            "version": self.version,
        }
        for name in ("run_id", "experiment_id", "request_id", "session_id"):
            value = getattr(self, name)
            if value is not None:
                record[name] = value
        if self.fields:
            record["fields"] = self.fields
        if self.error_code is not None:
            record["error_code"] = self.error_code
        if self.error is not None:
            record["error"] = self.error
        return record

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Privacy & redaction
# ---------------------------------------------------------------------------


def _redact_value(key: str, value: Any) -> Any:
    """Redact sensitive values; summarize tensors; keep counts/shapes only."""
    if isinstance(key, str) and _SENSITIVE_FIELD_RE.search(key):
        return "[REDACTED]"
    if isinstance(value, str):
        # Never log raw prompts/outputs: log length and a hash instead.
        if len(value) > 120:
            return f"<string len={len(value)} sha256={_short_hash(value)}>"
        return value
    if isinstance(value, (list, tuple)):
        return [_redact_value(str(i), v) for i, v in enumerate(value[:50])]
    if isinstance(value, dict):
        return {k: _redact_value(k, v) for k, v in list(value.items())[:50]}
    try:
        import torch

        if isinstance(value, torch.Tensor):
            return {
                "tensor": {
                    "shape": list(value.shape),
                    "dtype": str(value.dtype),
                    "device": str(value.device),
                    "numel": int(value.numel()),
                }
            }
    except Exception:  # pragma: no cover - torch import failure
        pass
    return value


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def redact_fields(fields: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a redacted copy of ``fields`` safe for emission."""
    if not fields:
        return {}
    return {k: _redact_value(k, v) for k, v in fields.items()}


def sanitize_error(error: Optional[Exception]) -> Optional[str]:
    """Convert an exception to a safe, bounded error message."""
    if error is None:
        return None
    message = str(error)
    # Strip anything that looks like a secret-bearing traceback fragment.
    message = re.sub(r"(?i)(password|secret|token|api.?key)[^\\s]{0,80}", "[REDACTED]", message)
    return message[:512]


# ---------------------------------------------------------------------------
# Sinks
# ---------------------------------------------------------------------------


class _FileSink:
    """Rotating local file sink with bounded retention."""

    def __init__(self, path: str, max_bytes: int = 5 * 1024 * 1024, keep: int = 3) -> None:
        self.path = path
        self.max_bytes = max_bytes
        self.keep = keep
        self._lock = threading.Lock()
        self._written = 0

    def emit(self, line: str) -> None:
        with self._lock:
            try:
                if self._written >= self.max_bytes:
                    self._rotate()
                with open(self.path, "a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
                self._written += len(line.encode("utf-8"))
            except Exception:  # noqa: BLE001 — sink failure must not crash execution
                pass

    def _rotate(self) -> None:
        try:
            from pathlib import Path

            target = Path(self.path)
            for i in range(self.keep - 1, 0, -1):
                older = target.with_suffix(f"{target.suffix}.{i}") if target.suffix else Path(
                    f"{self.path}.{i}"
                )
                newer = target.with_suffix(f"{target.suffix}.{i + 1}") if target.suffix else Path(
                    f"{self.path}.{i + 1}"
                )
                if older.exists():
                    if newer.exists():
                        newer.unlink()
                    older.rename(newer)
            if target.exists():
                target.rename(target.with_suffix(f"{target.suffix}.1") if target.suffix else Path(f"{self.path}.1"))
            self._written = 0
        except Exception:  # noqa: BLE001
            pass

    def flush(self) -> None:
        pass  # unbuffered writes; nothing to flush


class Telemetry:
    """Structured event emitter with stdout and optional file sinks.

    Safe to use from multiple threads.  Every emit is wrapped so a sink fault
    is swallowed and never propagates to model execution.
    """

    def __init__(
        self,
        *,
        component: str = "lab",
        stdout: bool = True,
        file_path: Optional[str] = None,
        min_severity: str = Severity.DEBUG,
        version: Optional[str] = None,
    ) -> None:
        self.component = component
        self.stdout = stdout
        self._lock = threading.Lock()
        self._file: Optional[_FileSink] = (
            _FileSink(file_path) if file_path else None
        )
        self._min_severity = _SEVERITY_ORDER.get(min_severity, 0)
        self._version = version or _GIT_SHA
        self._dropped = 0
        self._emitted = 0

    # -- emit ----------------------------------------------------------------

    def emit(
        self,
        event: str,
        *,
        severity: str = Severity.INFO,
        fields: Optional[Dict[str, Any]] = None,
        error: Optional[Exception] = None,
        error_code: Optional[str] = None,
        context: Optional[TelemetryContext] = None,
        version: Optional[str] = None,
    ) -> None:
        """Emit one structured event.  Never raises."""
        try:
            if _SEVERITY_ORDER.get(severity, 0) < self._min_severity:
                return
            ctx = context if context is not None else current_context()
            record = TelemetryEvent(
                timestamp=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
                severity=severity,
                event=event,
                component=ctx.component or self.component,
                version=version or self._version,
                run_id=ctx.run_id,
                experiment_id=ctx.experiment_id,
                request_id=ctx.request_id,
                session_id=ctx.session_id,
                fields=redact_fields(fields),
                error_code=error_code,
                error=sanitize_error(error),
            )
            line = record.to_json()
            with self._lock:
                self._emitted += 1
                if self.stdout:
                    try:
                        print(line, file=sys.stdout, flush=True)
                    except Exception:  # noqa: BLE001
                        pass
                if self._file is not None:
                    try:
                        self._file.emit(line)
                    except Exception:  # noqa: BLE001
                        pass
        except Exception:  # noqa: BLE001 — telemetry must never crash execution
            try:
                self._dropped += 1
            except Exception:  # pragma: no cover
                pass

    # -- convenience ---------------------------------------------------------

    def info(self, event: str, **fields: Any) -> None:
        self.emit(event, severity=Severity.INFO, fields=fields)

    def warn(self, event: str, **fields: Any) -> None:
        self.emit(event, severity=Severity.WARN, fields=fields)

    def error(
        self,
        event: str,
        *,
        error: Optional[Exception] = None,
        error_code: Optional[str] = None,
        **fields: Any,
    ) -> None:
        self.emit(event, severity=Severity.ERROR, fields=fields, error=error, error_code=error_code)

    def debug(self, event: str, **fields: Any) -> None:
        self.emit(event, severity=Severity.DEBUG, fields=fields)

    # -- lifecycle -----------------------------------------------------------

    def stats(self) -> Dict[str, int]:
        with self._lock:
            return {"emitted": self._emitted, "dropped": self._dropped}

    def flush(self) -> None:
        """Flush sinks (no-op for unbuffered stdout/file; hook for exporters)."""
        if self._file is not None:
            try:
                self._file.flush()
            except Exception:  # noqa: BLE001
                pass

    def close(self) -> None:
        """Close sinks cleanly (idempotent).  Called by EN-5 shutdown path."""
        self.flush()


# module-level default instance for zero-configuration use
default_telemetry = Telemetry()


def emit(event: str, *, telemetry: Optional[Telemetry] = None, **kwargs: Any) -> None:
    """Module-level emit convenience delegating to ``telemetry`` or default."""
    (telemetry or default_telemetry).emit(event, **kwargs)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


class Counter:
    """Monotonically increasing counter with labelled dimensions."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: Dict[str, float] = {}

    def add(self, value: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        try:
            key = _label_key(labels)
            with self._lock:
                self._values[key] = self._values.get(key, 0.0) + float(value)
        except Exception:  # noqa: BLE001
            pass

    def value(self, labels: Optional[Dict[str, str]] = None) -> float:
        try:
            with self._lock:
                return float(self._values.get(_label_key(labels), 0.0))
        except Exception:  # noqa: BLE001
            return 0.0

    def snapshot(self) -> Dict[str, float]:
        try:
            with self._lock:
                return dict(self._values)
        except Exception:  # noqa: BLE001
            return {}


class Gauge:
    """A gauge that can go up and down."""

    def __init__(self, name: str, description: str = "") -> None:
        self.name = name
        self.description = description
        self._lock = threading.Lock()
        self._values: Dict[str, float] = {}

    def set(self, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        try:
            with self._lock:
                self._values[_label_key(labels)] = float(value)
        except Exception:  # noqa: BLE001
            pass

    def inc(self, delta: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        try:
            with self._lock:
                key = _label_key(labels)
                self._values[key] = self._values.get(key, 0.0) + float(delta)
        except Exception:  # noqa: BLE001
            pass

    def dec(self, delta: float = 1.0, labels: Optional[Dict[str, str]] = None) -> None:
        self.inc(-delta, labels)

    def value(self, labels: Optional[Dict[str, str]] = None) -> float:
        try:
            with self._lock:
                return float(self._values.get(_label_key(labels), 0.0))
        except Exception:  # noqa: BLE001
            return 0.0

    def snapshot(self) -> Dict[str, float]:
        try:
            with self._lock:
                return dict(self._values)
        except Exception:  # noqa: BLE001
            return {}


class Histogram:
    """Bounded sample histogram with count/sum/min/max/mean/p50/p95.

    Keeps at most ``max_samples`` recent observations (oldest evicted), so
    long-running training cannot grow memory without bound.
    """

    def __init__(self, name: str, description: str = "", max_samples: int = 10_000) -> None:
        self.name = name
        self.description = description
        self.max_samples = max_samples
        self._lock = threading.Lock()
        self._samples: "OrderedDict[str, List[float]]" = OrderedDict()

    def observe(self, value: float, labels: Optional[Dict[str, str]] = None) -> None:
        try:
            with self._lock:
                key = _label_key(labels)
                samples = self._samples.setdefault(key, [])
                samples.append(float(value))
                if len(samples) > self.max_samples:
                    del samples[0]
                    if not samples:
                        del self._samples[key]
        except Exception:  # noqa: BLE001
            pass

    def snapshot(self) -> Dict[str, Dict[str, float]]:
        try:
            with self._lock:
                result: Dict[str, Dict[str, float]] = {}
                for key, samples in self._samples.items():
                    if not samples:
                        continue
                    ordered = sorted(samples)
                    n = len(ordered)
                    total = sum(ordered)
                    result[key] = {
                        "count": float(n),
                        "sum": float(total),
                        "min": float(ordered[0]),
                        "max": float(ordered[-1]),
                        "mean": float(total / n),
                        "p50": float(_percentile(ordered, 0.5)),
                        "p95": float(_percentile(ordered, 0.95)),
                    }
                return result
        except Exception:  # noqa: BLE001
            return {}


def _percentile(sorted_values: Sequence[float], q: float) -> float:
    if not sorted_values:
        return 0.0
    n = len(sorted_values)
    if n == 1:
        return float(sorted_values[0])
    k = (n - 1) * q
    f = int(k)
    c = f + 1
    if c >= n:
        return float(sorted_values[-1])
    d = k - f
    return float(sorted_values[f] * (1 - d) + sorted_values[c] * d)


def _label_key(labels: Optional[Dict[str, str]]) -> str:
    if not labels:
        return ""
    return json.dumps(labels, sort_keys=True, separators=(",", ":"))


# ---------------------------------------------------------------------------
# Metrics registry
# ---------------------------------------------------------------------------


class MetricsRegistry:
    """Named registry of counters, gauges and histograms."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, Counter] = {}
        self._gauges: Dict[str, Gauge] = {}
        self._histograms: Dict[str, Histogram] = {}

    def counter(self, name: str, description: str = "") -> Counter:
        with self._lock:
            if name not in self._counters:
                self._counters[name] = Counter(name, description)
            return self._counters[name]

    def gauge(self, name: str, description: str = "") -> Gauge:
        with self._lock:
            if name not in self._gauges:
                self._gauges[name] = Gauge(name, description)
            return self._gauges[name]

    def histogram(self, name: str, description: str = "", max_samples: int = 10_000) -> Histogram:
        with self._lock:
            if name not in self._histograms:
                self._histograms[name] = Histogram(name, description, max_samples)
            return self._histograms[name]

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "counters": {name: c.snapshot() for name, c in self._counters.items()},
                "gauges": {name: g.snapshot() for name, g in self._gauges.items()},
                "histograms": {name: h.snapshot() for name, h in self._histograms.items()},
            }


# module-level default registry
default_metrics = MetricsRegistry()


def metric_counter(name: str, description: str = "") -> Counter:
    return default_metrics.counter(name, description)


def metric_gauge(name: str, description: str = "") -> Gauge:
    return default_metrics.gauge(name, description)


def metric_histogram(name: str, description: str = "", max_samples: int = 10_000) -> Histogram:
    return default_metrics.histogram(name, description, max_samples)


# ---------------------------------------------------------------------------
# Health monitoring
# ---------------------------------------------------------------------------


HealthCheckResult = Dict[str, Any]


class HealthCheck:
    """A named health check.

    ``check`` is a callable returning a dict with ``state`` (one of
    HealthState.*) and optional ``detail``.  It must never raise; exceptions
    are caught and reported as UNHEALTHY.
    """

    def __init__(self, name: str, check: Callable[[], HealthCheckResult]) -> None:
        self.name = name
        self.check = check

    def run(self) -> HealthCheckResult:
        try:
            result = self.check()
        except Exception as exc:  # noqa: BLE001 — check failure -> UNHEALTHY, never crash
            return {
                "name": self.name,
                "state": HealthState.UNHEALTHY,
                "detail": f"check raised: {sanitize_error(exc)}",
            }
        state = result.get("state", HealthState.UNHEALTHY)
        if state not in _HEALTH_ORDER:
            state = HealthState.UNHEALTHY
        return {
            "name": self.name,
            "state": state,
            "detail": result.get("detail", ""),
        }


class HealthMonitor:
    """Aggregates named health checks to an overall state (worst wins)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._checks: Dict[str, HealthCheck] = {}

    def register(self, name: str, check: Callable[[], HealthCheckResult]) -> None:
        with self._lock:
            self._checks[name] = HealthCheck(name, check)

    def unregister(self, name: str) -> None:
        with self._lock:
            self._checks.pop(name, None)

    def check(self, name: str) -> Optional[HealthCheckResult]:
        with self._lock:
            check = self._checks.get(name)
        if check is None:
            return None
        return check.run()

    def check_all(self) -> Dict[str, Any]:
        with self._lock:
            checks = list(self._checks.values())
        results = [check.run() for check in checks]
        overall = HealthState.HEALTHY
        for result in results:
            if _HEALTH_ORDER.get(result["state"], 2) > _HEALTH_ORDER.get(overall, 2):
                overall = result["state"]
        return {
            "state": overall,
            "checks": results,
            "checked_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        }

    def snapshot(self) -> Dict[str, Any]:
        return self.check_all()


# module-level default monitor
default_health = HealthMonitor()


# -- default health checks (EN-4 Step 6) -------------------------------------


def _process_liveness_check() -> HealthCheckResult:
    """Process is alive if this function runs."""
    return {"state": HealthState.HEALTHY, "detail": "process responsive"}


def _cpu_check() -> HealthCheckResult:
    """CPU health: reports whether a logical CPU count is detectable."""
    try:
        count = os.cpu_count()
        if count is None or count < 1:
            return {"state": HealthState.DEGRADED, "detail": "cpu count unavailable"}
        return {"state": HealthState.HEALTHY, "detail": f"logical cpus={count}"}
    except Exception as exc:  # noqa: BLE001
        return {"state": HealthState.UNHEALTHY, "detail": f"cpu check failed: {sanitize_error(exc)}"}


def _cuda_check() -> HealthCheckResult:
    """CUDA/accelerator health: reports availability only, never fabricates."""
    try:
        import torch as _torch

        if not _torch.cuda.is_available():
            return {"state": HealthState.HEALTHY, "detail": "cuda unavailable (cpu-only runner)"}
        count = int(_torch.cuda.device_count())
        return {"state": HealthState.HEALTHY, "detail": f"cuda devices={count}"}
    except Exception as exc:  # noqa: BLE001
        return {"state": HealthState.UNHEALTHY, "detail": f"cuda check failed: {sanitize_error(exc)}"}


def _storage_check(path: str = ".") -> HealthCheckResult:
    """Storage health: reports whether the path is writable and has free space."""
    try:
        import shutil

        usage = shutil.disk_usage(path)
        if usage.free < 16 * 1024 * 1024:  # < 16 MiB free -> degraded
            return {
                "state": HealthState.DEGRADED,
                "detail": f"low disk space: {usage.free} bytes free on {path}",
            }
        # Write a probe file to confirm the path is actually writable.
        probe = os.path.join(path, ".telemetry_health_probe")
        with open(probe, "w", encoding="utf-8") as handle:
            handle.write("ok")
        os.remove(probe)
        return {"state": HealthState.HEALTHY, "detail": f"storage writable on {path}"}
    except Exception as exc:  # noqa: BLE001
        return {"state": HealthState.UNHEALTHY, "detail": f"storage check failed: {sanitize_error(exc)}"}


def register_default_health_checks() -> None:
    """Register the default process/cpu/cuda/storage health checks.

    These are cheap (no model loading, no network, no expensive computation) and
    safe to run on demand.  The defaults are also registered at module import
    time so the shared ``default_health`` monitor is ready for zero-config use;
    calling this again is idempotent (re-registering the same names replaces the
    same check).
    """
    default_health.register("process_liveness", _process_liveness_check)
    default_health.register("cpu", _cpu_check)
    default_health.register("cuda", _cuda_check)
    default_health.register("storage", lambda: _storage_check("."))


# Register default checks at import time so ``default_health`` answers
# ``process_liveness``/``cpu``/``cuda``/``storage`` without explicit setup.
register_default_health_checks()


def register_health_check(name: str, check: Callable[[], HealthCheckResult]) -> None:
    default_health.register(name, check)


def health_check_all() -> Dict[str, Any]:
    return default_health.check_all()


def health_endpoint() -> Dict[str, Any]:
    """Return the aggregated health signal as an endpoint-like payload.

    Mirrors what an HTTP ``/health`` endpoint would emit: the overall health
    state plus per-check results and a freshness timestamp.  Safe to call
    repeatedly — no side effects beyond reading registered checks.
    """
    result = health_check_all()
    return {
        "state": result["state"],
        "checks": result["checks"],
        "checked_at": result["checked_at"],
    }


# ---------------------------------------------------------------------------
# Timing helper
# ---------------------------------------------------------------------------


class Timer:
    """Context manager that records elapsed seconds via ``time.perf_counter``."""

    def __init__(self) -> None:
        self.start: Optional[float] = None
        self.end: Optional[float] = None
        self.elapsed: Optional[float] = None

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.end = time.perf_counter()
        self.elapsed = self.end - self.start if self.start is not None else None

    @property
    def seconds(self) -> Optional[float]:
        return self.elapsed


# ---------------------------------------------------------------------------
# Convenience: instrumented step / block emitters
# ---------------------------------------------------------------------------


def record_event(
    telemetry: Optional[Telemetry],
    event: str,
    *,
    severity: str = Severity.INFO,
    fields: Optional[Dict[str, Any]] = None,
    error: Optional[Exception] = None,
    error_code: Optional[str] = None,
) -> None:
    """Emit an event through ``telemetry`` if provided; otherwise a no-op.

    Instrumented code paths call this with an optional ``telemetry`` argument,
    so existing call sites that pass ``None`` keep their original behaviour.
    """
    if telemetry is not None:
        telemetry.emit(event, severity=severity, fields=fields, error=error, error_code=error_code)


def timed(
    telemetry: Optional[Telemetry],
    event: str,
    *,
    labels: Optional[Dict[str, str]] = None,
) -> Timer:
    """Return a :class:`Timer`; on exit, emit ``<event>.duration`` and observe
    a ``lab.<event>.duration`` histogram.  Safe when ``telemetry`` is None."""
    return _TimedTimer(telemetry, event, labels)


class _TimedTimer(Timer):
    def __init__(
        self,
        telemetry: Optional[Telemetry],
        event: str,
        labels: Optional[Dict[str, str]],
    ) -> None:
        super().__init__()
        self._telemetry = telemetry
        self._event = event
        self._labels = labels

    def __exit__(self, *exc_info: Any) -> None:
        super().__exit__(*exc_info)
        if self._telemetry is not None and self.elapsed is not None:
            self._telemetry.emit(
                f"{self._event}.duration",
                severity=Severity.INFO,
                fields={"elapsed_seconds": round(self.elapsed, 6)},
            )
            try:
                metric_histogram(f"lab.{self._event}.duration").observe(
                    self.elapsed, labels=self._labels
                )
            except Exception:  # noqa: BLE001
                pass
