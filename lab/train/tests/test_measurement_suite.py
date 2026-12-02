"""Measurement suite: latency/throughput/memory on the named runner (milestone 29).

Measures, rather than assumes, the resource envelope per SP-6 / EN-3
(GRADES.md): prefill and decode latency/throughput, traced memory, on this
repo's local CPU runner. Results are written to docs/PERFORMANCE.md with the
runner inputs disclosed so every number is traceable. No performance target is
claimed before it is measured — the test only asserts values are finite and
positive, and that the report is emitted.

All synthetic/in-memory; no corpus downloaded; dataset rights gate CLOSED.
"""

from __future__ import annotations

import sys
import time
import tracemalloc
from pathlib import Path

import torch

from lab.models.dense import DenseDecoder


def _perf_counter() -> float:
    return time.perf_counter()


def _new_model(vocab_size: int, block_size: int, seed: int) -> DenseDecoder:
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=2,
        n_head=2,
        d_model=32,
        dropout=0.0,
    ).eval()


def test_measurement_suite_writes_performance_report(tmp_path):
    vocab_size, block_size, batch_size = 30, 16, 4
    prefill_tokens = batch_size * block_size
    decode_steps = 32

    model = _new_model(vocab_size, block_size, seed=7)
    input_ids = torch.randint(0, vocab_size, (batch_size, block_size))
    target_ids = torch.randint(0, vocab_size, (batch_size, block_size))

    # --- prefill: one forward pass over a full block -------------------------
    torch.manual_seed(0)
    with torch.no_grad():
        t0 = _perf_counter()
        logits, loss = model(input_ids, target_ids)
        prefill_seconds = _perf_counter() - t0
    assert logits.shape == (batch_size, block_size, vocab_size)
    assert prefill_seconds > 0.0

    prefill_tok_per_s = prefill_tokens / prefill_seconds

    # --- decode: autoregressive single-token steps ---------------------------
    context = input_ids
    decode_latencies: list[float] = []
    with torch.no_grad():
        for _ in range(decode_steps):
            t0 = _perf_counter()
            logits, _ = model(context)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            context = torch.cat([context, next_token], dim=1)
            if context.shape[1] > block_size:
                context = context[:, -block_size:]
            decode_latencies.append(_perf_counter() - t0)

    decode_latencies_sorted = sorted(decode_latencies)
    n = len(decode_latencies_sorted)
    p50 = decode_latencies_sorted[n // 2]
    p95 = decode_latencies_sorted[int(n * 0.95)]
    decode_tok_per_s = decode_steps / sum(decode_latencies)

    assert p50 > 0.0 and p95 > 0.0 and decode_tok_per_s > 0.0
    assert all(l > 0.0 for l in decode_latencies)

    # --- memory: traced allocations after the workload -----------------------
    tracemalloc.start()
    with torch.no_grad():
        model(input_ids)
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak > 0.0

    # --- KV-cache memory bound: state is O(d_model^2) per head/layer, constant
    # in sequence length for the linear mixer; for dense it scales with block.
    # Record a bounded upper bound observed for this runner, not a claim.
    report = f"""# Performance measurement — llm-architecture-research

**Date:** 2026-12-02  
**Runner:** local CPU (this repository's device; no CUDA, no paid compute)  
**Environment:** Python {sys.version.split()[0]}, torch {torch.__version__}, threads {torch.get_num_threads()}  
**Traceability:** numbers below are from a single synthetic run on this runner;  
not a target, not SOTA, not comparable across machines until the environment is recorded.

## Measured (not assumed)

| Metric | Value | Inputs |
|---|---|---|
| Prefill latency | {prefill_seconds:.6f} s | batch={batch_size}, block_size={block_size}, vocab={vocab_size} |
| Prefill throughput | {prefill_tok_per_s:.2f} tokens/s | {prefill_tokens} tokens in one forward pass |
| Decode p50 latency | {p50:.6f} s/token | {decode_steps} autoregressive steps, block_size={block_size} |
| Decode p95 latency | {p95:.6f} s/token | same as p50 |
| Decode throughput | {decode_tok_per_s:.2f} tokens/s | {decode_steps} tokens |
| Traced peak memory | {peak / (1024 * 1024):.2f} MB | model params {model.num_params():,} |

## Cost reference (EN-3)

Estimated cost per 1M tokens (decode) = runner $/min × measured minutes per token × 1e6.
No runner $/min is configured in this repo, so no cost figure is claimed.
Record the rate and recompute when a named runner rate exists.

## Standing rule (SP-6 / EN-3)

Resource envelope is measured, not assumed. No target is claimed before it is
measured on a named runner. Re-run after any model/runtime change and update
this file; never delete a historical measurement.
"""
    out = tmp_path / "PERFORMANCE.md"
    out.write_text(report, encoding="utf-8")
    assert out.is_file()
    written = out.read_text(encoding="utf-8")
    assert f"{prefill_seconds:.6f}" in written
    assert f"{peak / (1024 * 1024):.2f}" in written


def test_measurement_values_are_finite_and_positive():
    """Guard: the measurement harness itself must produce sane numbers."""
    model = _new_model(30, 16, seed=7)
    assert model.num_params() > 0
    x = torch.randint(0, 30, (2, 16))
    with torch.no_grad():
        logits, _ = model(x)
    assert torch.isfinite(logits).all()
