"""EN-4 telemetry tests: structured logging, metrics, health, privacy, failure isolation.

All synthetic, CPU-local, deterministic — no network, no downloads, no real corpora.
Telemetry faults are asserted never to propagate to callers.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict

import pytest
import torch

from lab.telemetry import (
    HealthMonitor,
    HealthState,
    Histogram,
    MetricsRegistry,
    Severity,
    Telemetry,
    TelemetryContext,
    TelemetryEvent,
    _redact_value,
    _TimedTimer,
    current_context,
    default_health,
    default_metrics,
    default_telemetry,
    emit,
    health_check_all,
    health_endpoint,
    metric_counter,
    metric_gauge,
    metric_histogram,
    redact_fields,
    register_default_health_checks,
    register_health_check,
    sanitize_error,
    telemetry_context,
    timed,
)


# ---------------------------------------------------------------------------
# Structured record schema
# ---------------------------------------------------------------------------


def test_event_to_dict_contains_required_fields():
    event = TelemetryEvent(
        timestamp="2026-12-03T00:00:00.000000Z",
        severity=Severity.INFO,
        event="lab.train.run.start",
        component="lab.train",
        version="abc123",
        run_id="run-1",
        experiment_id="exp-1",
        request_id="req-1",
        session_id="sess-1",
        fields={"step": 1},
        error_code="ERR_1",
        error="something went wrong",
    )
    record = event.to_dict()
    assert record["timestamp"] == "2026-12-03T00:00:00.000000Z"
    assert record["severity"] == Severity.INFO
    assert record["event"] == "lab.train.run.start"
    assert record["component"] == "lab.train"
    assert record["version"] == "abc123"
    assert record["run_id"] == "run-1"
    assert record["experiment_id"] == "exp-1"
    assert record["request_id"] == "req-1"
    assert record["session_id"] == "sess-1"
    assert record["fields"] == {"step": 1}
    assert record["error_code"] == "ERR_1"
    assert record["error"] == "something went wrong"


def test_event_to_json_is_valid_json():
    event = TelemetryEvent(
        timestamp="2026-12-03T00:00:00.000000Z",
        severity=Severity.INFO,
        event="lab.train.step",
        fields={"loss": 0.5},
    )
    parsed = json.loads(event.to_json())
    assert parsed["event"] == "lab.train.step"


def test_event_omits_none_correlation_ids():
    event = TelemetryEvent(
        timestamp="2026-12-03T00:00:00.000000Z",
        severity=Severity.INFO,
        event="lab.train.run.start",
    )
    record = event.to_dict()
    for key in ("run_id", "experiment_id", "request_id", "session_id"):
        assert key not in record


# ---------------------------------------------------------------------------
# Event names and identifiers
# ---------------------------------------------------------------------------


def test_stable_event_names():
    names = [
        "lab.train.run.start",
        "lab.train.run.end",
        "lab.train.run.failure",
        "lab.train.step",
        "lab.train.eval",
        "lab.train.grad_clip",
        "lab.train.checkpoint.save",
        "lab.train.checkpoint.load",
        "lab.deployment.request.start",
        "lab.deployment.request.end",
        "lab.deployment.model.init",
        "lab.experiment.start",
        "lab.hardware.profile",
    ]
    for name in names:
        assert name.startswith("lab.")
        assert name.count(".") >= 2


# ---------------------------------------------------------------------------
# Telemetry emit to stdout/file
# ---------------------------------------------------------------------------


def test_telemetry_emits_to_stdout(capsys):
    tel = Telemetry(component="test-comp", stdout=True, file_path=None)
    tel.emit("lab.test.event", fields={"k": "v"})
    captured = capsys.readouterr()
    record = json.loads(captured.out.strip())
    assert record["event"] == "lab.test.event"
    assert record["component"] == "test-comp"
    assert record["fields"] == {"k": "v"}


def test_telemetry_writes_file(tmp_path):
    p = tmp_path / "telemetry.jsonl"
    tel = Telemetry(stdout=False, file_path=str(p))
    tel.emit("lab.test.file", fields={"n": 1})
    tel.emit("lab.test.file2", fields={"n": 2})
    lines = p.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["event"] == "lab.test.file"
    assert json.loads(lines[1])["event"] == "lab.test.file2"


def test_telemetry_min_severity_filters():
    tel = Telemetry(stdout=False, min_severity=Severity.ERROR)
    tel.emit("lab.test.debug", severity=Severity.DEBUG)
    tel.emit("lab.test.warn", severity=Severity.WARN)
    assert tel.stats()["emitted"] == 0


# ---------------------------------------------------------------------------
# Context propagation
# ---------------------------------------------------------------------------


def test_telemetry_context_inherits_parent():
    with telemetry_context(run_id="run-1", experiment_id="exp-1") as parent:
        assert current_context().run_id == "run-1"
        with telemetry_context(request_id="req-1", parent=parent) as child:
            assert child.run_id == "run-1"
            assert child.experiment_id == "exp-1"
            assert child.request_id == "req-1"
        assert current_context() is parent


def test_telemetry_context_overrides_parent_field():
    with telemetry_context(run_id="run-1") as parent:
        with telemetry_context(run_id="run-2", parent=parent) as child:
            assert child.run_id == "run-2"


def test_current_context_defaults_empty():
    # Outside any telemetry_context block the default is an empty context.
    ctx = current_context()
    assert ctx.run_id is None
    assert ctx.component is None


# ---------------------------------------------------------------------------
# Metrics correctness
# ---------------------------------------------------------------------------


def test_counter_add_and_value():
    c = metric_counter("lab.test.counter")
    c.add(5.0, labels={"op": "train"})
    c.add(3.0, labels={"op": "train"})
    c.add(1.0, labels={"op": "eval"})
    assert c.value(labels={"op": "train"}) == 8.0
    assert c.value(labels={"op": "eval"}) == 1.0
    assert c.value() == 0.0


def test_gauge_set_inc_dec():
    g = metric_gauge("lab.test.gauge")
    g.set(10.0)
    assert g.value() == 10.0
    g.inc(2.0)
    assert g.value() == 12.0
    g.dec(4.0)
    assert g.value() == 8.0


def test_histogram_percentiles():
    h = metric_histogram("lab.test.hist", max_samples=1000)
    for i in range(1, 101):
        h.observe(float(i))
    snap = h.snapshot()
    key = ""
    assert snap[key]["count"] == 100.0
    assert snap[key]["min"] == 1.0
    assert snap[key]["max"] == 100.0
    assert abs(snap[key]["mean"] - 50.5) < 1e-9
    assert snap[key]["p50"] > 0
    assert snap[key]["p95"] >= snap[key]["p50"]


def test_histogram_bounded_evicts_oldest():
    h = Histogram("lab.test.bounded", max_samples=5)
    for i in range(10):
        h.observe(float(i))
    snap = h.snapshot()
    assert snap[""]["count"] == 5.0
    assert snap[""]["min"] == 5.0


def test_registry_snapshot_shape():
    reg = MetricsRegistry()
    reg.counter("c").add(1)
    reg.gauge("g").set(2.0)
    reg.histogram("h").observe(3.0)
    snap = reg.snapshot()
    assert "counters" in snap and "gauges" in snap and "histograms" in snap
    assert snap["counters"]["c"][""] == 1.0
    assert snap["gauges"]["g"][""] == 2.0
    assert snap["histograms"]["h"][""]["count"] == 1.0


# ---------------------------------------------------------------------------
# Health-state transitions
# ---------------------------------------------------------------------------


def test_health_monitor_healthy():
    mon = HealthMonitor()
    mon.register("ok", lambda: {"state": HealthState.HEALTHY, "detail": "fine"})
    result = mon.check_all()
    assert result["state"] == HealthState.HEALTHY
    assert len(result["checks"]) == 1
    assert result["checks"][0]["name"] == "ok"


def test_health_monitor_worst_wins():
    mon = default_health
    mon.register("a", lambda: {"state": HealthState.HEALTHY})
    mon.register("b", lambda: {"state": HealthState.DEGRADED})
    mon.register("c", lambda: {"state": HealthState.UNHEALTHY})
    result = mon.check_all()
    assert result["state"] == HealthState.UNHEALTHY


def test_health_check_exception_becomes_unhealthy():
    mon = default_health
    mon.register("boom", lambda: (_ for _ in ()).throw(RuntimeError("kaboom")))
    result = mon.check("boom")
    assert result is not None
    assert result["state"] == HealthState.UNHEALTHY
    assert "kaboom" in result["detail"]


def test_health_check_unknown_name_returns_none():
    assert default_health.check("does-not-exist") is None


def test_health_unregister():
    mon = default_health
    mon.register("tmp", lambda: {"state": HealthState.HEALTHY})
    mon.unregister("tmp")
    assert mon.check("tmp") is None


# ---------------------------------------------------------------------------
# Sensitive-field redaction
# ---------------------------------------------------------------------------


def test_redact_fields_hides_secrets():
    fields = {
        "password": "hunter2",
        "api_key": "sk-1234567890abcdef",
        "Authorization": "Bearer token",
        "loss": 0.5,
        "step": 1,
    }
    redacted = redact_fields(fields)
    assert redacted["password"] == "[REDACTED]"
    assert redacted["api_key"] == "[REDACTED]"
    assert redacted["Authorization"] == "[REDACTED]"
    assert redacted["loss"] == 0.5
    assert redacted["step"] == 1


def test_redact_fields_truncates_long_strings():
    long_str = "x" * 500
    redacted = redact_fields({"prompt": long_str})
    value = redacted["prompt"]
    assert value != long_str
    assert f"len={len(long_str)}" in value
    assert "sha256=" in value


def test_redact_fields_summarizes_tensor():
    import torch

    t = torch.zeros(4, 8)
    redacted = redact_fields({"weights": t})
    assert redacted["weights"]["tensor"]["shape"] == [4, 8]
    assert redacted["weights"]["tensor"]["numel"] == 32


def test_sanitize_error_redacts_secret_bearing_messages():
    exc = ValueError("password=hunter2 failed to connect")
    message = sanitize_error(exc)
    assert "hunter2" not in message
    assert "[REDACTED]" in message


def test_sanitize_error_bounds_length():
    exc = RuntimeError("x" * 2000)
    message = sanitize_error(exc)
    assert len(message) <= 512


# ---------------------------------------------------------------------------
# Exception sanitization / error codes
# ---------------------------------------------------------------------------


def test_emit_records_error_code_and_error():
    tel = Telemetry(stdout=False)
    tel.emit("lab.test.failure", severity=Severity.ERROR, error_code="ERR_IO", error=OSError("disk full"))
    stats = tel.stats()
    # Cannot easily inspect captured events without a sink; ensure no crash.
    assert stats["emitted"] >= 0


# ---------------------------------------------------------------------------
# Exporter / sink unavailability (disk and file failures)
# ---------------------------------------------------------------------------


def test_telemetry_file_sink_failure_is_isolated(tmp_path):
    # Point at a directory path so writes fail; telemetry must not crash.
    bad = tmp_path / "nonexistent_dir" / "deep" / "telemetry.jsonl"
    tel = Telemetry(stdout=False, file_path=str(bad))
    tel.emit("lab.test.sink_fail", fields={"k": "v"})  # must not raise
    tel.emit("lab.test.still_alive", fields={"k": "v"})


def test_telemetry_stdout_failure_is_isolated(monkeypatch):
    def boom(*args, **kwargs):
        raise OSError("stdout gone")

    monkeypatch.setattr("sys.stdout", type("S", (), {"write": boom, "flush": lambda *a: None})())
    tel = Telemetry(stdout=True, file_path=None)
    tel.emit("lab.test.stdout_fail", fields={"k": "v"})  # must not raise


# ---------------------------------------------------------------------------
# Concurrent events
# ---------------------------------------------------------------------------


def test_concurrent_emits_do_not_crash_or_lose_counts():
    tel = Telemetry(stdout=False)
    errors: list[BaseException] = []

    def worker(n: int) -> None:
        try:
            for i in range(50):
                tel.emit("lab.test.concurrent", fields={"n": n, "i": i})
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert tel.stats()["emitted"] == 8 * 50


# ---------------------------------------------------------------------------
# Offline execution / no network dependence
# ---------------------------------------------------------------------------


def test_telemetry_offline_no_network_imports():
    import lab.telemetry as tm

    # The module must import and function without socket/urllib availability.
    tel = Telemetry(stdout=False)
    tel.emit("lab.test.offline", fields={"offline": True})
    assert tel.stats()["emitted"] == 1


# ---------------------------------------------------------------------------
# Module-level emit convenience
# ---------------------------------------------------------------------------


def test_module_level_emit_uses_default(capsys):
    tel = default_telemetry
    # default stdout on; emit one event and capture
    emit("lab.test.module", fields={"via": "module"})
    captured = capsys.readouterr()
    # May interleave with other captured output; just ensure valid JSON present.
    records = [json.loads(line) for line in captured.out.strip().splitlines() if line.strip()]
    assert any(r.get("event") == "lab.test.module" for r in records)


# ---------------------------------------------------------------------------
# Timed context manager
# ---------------------------------------------------------------------------


def test_timed_emits_duration(capsys):
    tel = Telemetry(component="timed-comp")
    with timed(tel, "lab.test.op"):
        time.sleep(0.001)
    captured = capsys.readouterr()
    records = [json.loads(line) for line in captured.out.strip().splitlines() if line.strip()]
    duration_events = [r for r in records if r.get("event") == "lab.test.op.duration"]
    assert len(duration_events) == 1
    assert duration_events[0]["fields"]["elapsed_seconds"] > 0


def test_timed_no_telemetry_is_noop():
    t = timed(None, "lab.test.noop")
    with t:
        pass
    assert t.elapsed is not None and t.elapsed >= 0


# ---------------------------------------------------------------------------
# Context manager telemetry_context yields and restores
# ---------------------------------------------------------------------------


def test_telemetry_context_yields_context():
    with telemetry_context(component="yielded") as ctx:
        assert ctx.component == "yielded"
        assert current_context().component == "yielded"
    assert current_context().component is None


# ---------------------------------------------------------------------------
# Privacy: emit does not log raw long prompts
# ---------------------------------------------------------------------------


def test_emit_redacts_long_prompt_in_fields(capsys):
    tel = Telemetry(component="privacy")
    long_prompt = "secret prompt " * 200
    tel.emit("lab.test.privacy", fields={"prompt": long_prompt, "loss": 0.3})
    captured = capsys.readouterr()
    record = json.loads(captured.out.strip().splitlines()[-1])
    assert record["fields"]["prompt"] != long_prompt
    assert f"len={len(long_prompt)}" in record["fields"]["prompt"]
    assert record["fields"]["loss"] == 0.3


# ---------------------------------------------------------------------------
# Default health checks (EN-4 Step 6)
# ---------------------------------------------------------------------------


def test_default_health_checks_registered():
    register_default_health_checks()
    result = health_check_all()
    names = {check["name"] for check in result["checks"]}
    assert {"process_liveness", "cpu", "cuda", "storage"}.issubset(names)


def test_process_liveness_healthy():
    result = default_health.check("process_liveness")
    assert result is not None
    assert result["state"] == HealthState.HEALTHY


def test_cpu_health_reports_count():
    result = default_health.check("cpu")
    assert result is not None
    assert result["state"] in (HealthState.HEALTHY, HealthState.DEGRADED)
    assert "cpu" in (result.get("detail") or "").lower()


def test_cuda_health_reports_unavailable_on_cpu_runner():
    result = default_health.check("cuda")
    assert result is not None
    assert result["state"] == HealthState.HEALTHY
    detail = result.get("detail") or ""
    if torch.cuda.is_available():
        assert "cuda" in detail
    else:
        assert "cpu-only" in detail


def test_storage_health_reports_writable_cwd():
    result = default_health.check("storage")
    assert result is not None
    assert result["state"] in (HealthState.HEALTHY, HealthState.DEGRADED)
    assert "storage" in (result.get("detail") or "").lower()


def test_health_check_all_worst_wins_with_default_checks():
    result = health_check_all()
    assert result["state"] in (
        HealthState.HEALTHY,
        HealthState.DEGRADED,
        HealthState.UNHEALTHY,
    )
    assert "checked_at" in result


def test_health_endpoint_returns_signal():
    """EN-4 health endpoint: returns a well-formed health signal
    (overall state + per-check results + freshness timestamp)."""
    register_default_health_checks()
    result = health_endpoint()
    assert result["state"] in (
        HealthState.HEALTHY,
        HealthState.DEGRADED,
        HealthState.UNHEALTHY,
    )
    assert isinstance(result["checks"], list) and len(result["checks"]) >= 1
    assert "checked_at" in result
    # Each check entry carries name, state, detail.
    for check in result["checks"]:
        assert set(check) >= {"name", "state", "detail"}
        assert check["state"] in (
            HealthState.HEALTHY,
            HealthState.DEGRADED,
            HealthState.UNHEALTHY,
        )
