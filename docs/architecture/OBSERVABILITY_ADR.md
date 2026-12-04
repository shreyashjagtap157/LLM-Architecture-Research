# Architecture Decision Record — Observability & Health Monitoring (EN-4)

Status: accepted
Owner: laboratory maintainer
Date: 2026-12-03
Related requirements: GRADES.md EN-4 ("Observability: structured logs, counters, a health signal")

## Context

The laboratory exposes training, evaluation, checkpointing, inference/deployment,
and hardware measurement paths (``lab/train``, ``lab/deployment``,
``lab/hardware``, ``lab/experiment``), but there is no unified observability
layer. Events are emitted as ad-hoc print statements or implicit JSON run
records; there is no stable event schema, no correlation across run/experiment/
request boundaries, no health model, and no privacy-conscious redaction.

EN-4 requires structured logs, counters, and a health signal that can diagnose
failures and resource behaviour without exposing sensitive information, and
without introducing mandatory external services or network access.

## Decision

Implement a single offline-first observability module, ``lab/telemetry``,
providing:

1. **Structured JSON logging** — one immutable `TelemetryEvent` per line,
   emitted to stdout and/or a rotating local file. Fields: timestamp (UTC
   ISO-8601), severity, stable event name, component, run/experiment/request
   correlation ids, process version (git SHA), redacted fields, optional error
   code.

2. **Context propagation** — `contextvars`-based correlation context
   (run_id, experiment_id, request_id, component) plus a `telemetry_context`
   context manager, so nested training/inference calls inherit the active ids.

3. **Metrics** — thread-safe `Counter`, `Gauge`, and `Histogram` in a named
   `MetricsRegistry`, with bounded histogram samples and snapshots exposing
   count/sum/min/max/mean/p50/p95.

4. **Health monitoring** — `HealthMonitor` registers named `HealthCheck`s;
   each returns `HEALTHY`/`DEGRADED`/`UNHEALTHY`; the monitor aggregates to a
   single overall state (worst wins). Failing checks degrade rather than crash.

5. **Privacy-first redaction** — sensitive field names
   (password, secret, token, api_key, credential, authorization, …) are
   redacted by default; tensors are summarized as shape/dtype; raw prompts and
   raw outputs are never logged by default (counts only).

6. **Failure isolation** — every emit, sink, metric, and health call is wrapped
   so a telemetry fault can never crash model execution. Offline operation:
   no network, no mandatory external service or collector; stdout + local file
   only.

## Event naming (stable)

Events use the `lab.<domain>.<verb>[.noun]` convention. Training:
`lab.train.run.start/end/failure`, `lab.train.step`, `lab.train.eval`,
`lab.train.grad_clip`, `lab.train.checkpoint.save/load/restore`.
Deployment: `lab.deployment.request.start/end/failure`,
`lab.deployment.model.init/reload/unload`. Experiments:
`lab.experiment.start/end`. Hardware: `lab.hardware.profile`.
Telemetry internal: `lab.telemetry.buffer.drop`, `*.duration` for timing.

## Instrumentation model

Instrumented functions accept an optional keyword `telemetry: Telemetry = None`.
When `None` (the default) the existing behaviour is unchanged — fully backward
compatible. When provided, events are emitted at stable points. No stable model
architecture specification is altered; telemetry is an orthogonal operational
layer.

## Alternatives considered

* **OpenTelemetry SDK/collector** — rejected as a *mandatory* dependency: it
  introduces network/exporter complexity and is not needed for local,
  offline-first operation. Optional OTel-style exporters can be added later as
  sinks without changing the event model.
* **stdlib `logging` only** — insufficient: no typed event model, no metrics,
  no health, no bounded buffers, no structured correlation context.
* **Third-party telemetry/APM agents** — rejected: network dependence and
  offline-first conflict; also adds supply-chain surface the licence gate
  (EN-1) would have to review.

## Privacy & safety

* Default exclusion: raw prompts, raw outputs, credentials, tensors are not
  logged (counts/shapes only).
* Redaction: sensitive key names are replaced with `[REDACTED]`.
* Health results never expose secrets, prompts, or internal config.
* Metrics distinguish measured vs estimated; unavailable metrics are reported
  explicitly rather than fabricated.

## Metrics kept distinguishable

Training metrics (`lab.train.step.duration`, `lab.train.grad_clip`),
model-quality metrics (loss via `lab.train.eval`), resource metrics
(`lab.hardware.profile`), and operational metrics
(`lab.deployment.request.*`) are recorded under separate event/metric names so
they can be queried and alerted independently.
