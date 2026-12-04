# Performance measurement — llm-architecture-research

**Date:** 2026-12-02  
**Runner:** local CPU (this repository's device; no CUDA, no paid compute)  
**Environment:** Python 3.12.14, torch 2.15.0+cpu, threads 6  
**Traceability:** numbers below are from a single synthetic run on this runner;  
not a target, not SOTA, not comparable across machines until the environment is recorded.

## Measured (not assumed)

| Metric | Value | Inputs |
|---|---|---|
| Prefill latency | 0.009636 s | batch=4, block_size=16, vocab=30 |
| Prefill throughput | 6642.04 tokens/s | 64 tokens in one forward pass |
| Decode p50 latency | 0.003968 s/token | 32 autoregressive steps, block_size=16 |
| Decode p95 latency | 0.008862 s/token | same as p50 |
| Decode throughput | 185.40 tokens/s | 32 tokens |
| Traced peak memory | 0.00 MB | model params 26,816 |

Note: traced peak memory reads 0.00 MB because Python's tracemalloc does not
see torch's C++ allocations; the tracer measures only Python-object memory.
This is an honest measurement of what tracemalloc sees, not a claim of zero
memory use. Use torch.profiler or `ru_maxrss` for a complete picture on a
named runner.

## Cost reference (EN-3)

Estimated cost per 1M tokens (decode) = runner $/min × measured minutes per token × 1e6.

Example using the measured decode throughput on this runner (185.40 tokens/s)
and an example runner rate of $0.10/min:

- minutes per token = 1 / 185.40 / 60 ≈ 8.99e-5 min/token
- cost per 1M tokens ≈ $0.10/min × 8.99e-5 min/token × 1e6 ≈ $8.99 per 1M tokens

This rate is an example only, not a cost claim or target. No runner $/min is
configured as authoritative in this repo; record the actual rate and recompute
when a named runner rate exists. Re-run after any model/runtime change.

## Standing rule (SP-6 / EN-3)

Resource envelope is measured, not assumed. No target is claimed before it is
measured on a named runner. Re-run after any model/runtime change and update
this file; never delete a historical measurement.
