# Evidence matrix — LLM Architecture Laboratory

**Date:** 2026-12-02  
**Author:** Kimi Code (local agent), repo `llm-architecture-research`, branch `main`  
**Status:** current snapshot; regenerate and date on every milestone.  
**Scope:** everything verified in this repo. Nothing here is claimed as "state of the art" without an independent, matched-baseline comparison. No corpus has been downloaded, materialized, trained on, or evaluated; the dataset rights gate remains **CLOSED**.

## How to read

Each row is one evidence item with:

- **Item** — what was measured or reviewed.
- **Kind** — one of `established` (published knowledge, cited), `paper_claim` (a claim made by an external paper, not verified here), `verified` (run and passed in this repo, with commit/test evidence), `hypothesis` (a design direction under test, no confirmed result yet), `rejected` (investigated and not adopted, with reason).
- **Evidence** — commit SHA, test count, file path, or citation that proves the kind.
- **Status** — `current` (still true on HEAD), `superseded`, `blocked` (gate/dependency prevents completion).

Rows are additive. Never delete a row to make a claim look stronger; mark it `rejected` or `superseded` with the reason instead.

## Matrix

| # | Item | Kind | Evidence | Status |
|---|------|------|----------|--------|
| E-1 | Dataset rights gate is CLOSED: no corpus downloaded/materialized/trained/evaluated until rights review and explicit human approval | verified | `docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md`; `experiments/v11_prototypes/dataset_rights_gate.py` (10 tests, fail-closed) | current |
| E-2 | All lab/harness/v11 tests are synthetic, CPU-local, deterministic; no network/downloads/global installs | verified | `lab/hardware/tests/test_hardware.py` header; `lab/compression/tests/test_compression.py`; `.venv/` repo-local | current |
| E-3 | Full suite passes on current main: 519 passed | verified | `pytest -q lab/ experiments/harness/tests experiments/v11_prototypes/tests` → 519 passed | current |
| E-25 | Milestone: EN-4 observability — structured JSON telemetry with contextvars correlation, Counter/Gauge/Histogram metrics, privacy-redacted HealthMonitor (process/cpu/cuda/storage default checks), hardware profiling (`HardwareProfile`/`hardware_profile` measuring CPU/RAM/storage/CUDA, never fabricates), wired into `lab/train/run` and `lab/experiment` | verified | commit `9e8beec`; `lab/telemetry.py` (41 tests); `lab/hardware/__init__.py`; `docs/architecture/OBSERVABILITY_ADR.md`; full suite 493 passed at `9e8beec` | current |
| E-26 | Trainable hybrid decoder + matched dense/hybrid pilot — `HybridDecoder` (embedding + HybridStack + norm + tied lm_head + generation with recurrent-state carry + explicit `reset_states`), `build_model()` config-driven construction (§5.3), per-layer `mixers` schedule on `HybridStack` (§4.3), 14 new property tests; synthetic matched-parameter pilot: dense val_loss 1.3518 (26,368 params) vs hybrid val_loss 1.3547 (27,360 params), both train stably, no superiority claimed (§5.4) | verified | commit `5641860`; `lab/models/hybrid_decoder.py`; `lab/models/__init__.py`; `lab/models/hybrid_block.py`; `lab/models/tests/test_hybrid_decoder.py`; `run_hybrid_vs_dense_pilot.py`; full suite 507 passed | current |
| E-27 | Milestone 26: kernel adoption on measured gain — `benchmark_matmul_kernels` run on the local CPU runner with `KernelSpecializationGate` (1.10x threshold); measured blocked-matmul speedups 0.42x / 0.09x / 0.05x at 64/128/256, all below threshold → verdict `keep_naive_baseline`; full hardware environment recorded; no specialized kernel/runtime path adopted | verified | commit (M-26); `run_matmul_kernel_decision.py`; `results/kernel_decision_2026-12-04.json`; `lab/hardware/tests/test_hardware.py` M-26 tests | current |
| E-28 | GQA operator pilot matched vs dense control (v10 §4.5 / §11.3) — `GQADecoder` (grouped-query attention, n_kv_head key/value heads shared across n_head query heads) added to `lab/models/dense.py`, `build_model` "gqa" family, 10 new property tests (causality, determinism, generation, KV-head grouping, param efficiency); multi-seed synthetic pilot: dense val_loss 1.3516 (26,368 params) vs GQA val_loss 1.3493 (23,168 params), both train stably, registry chains valid, no superiority claimed (§5.4) | verified | `lab/models/dense.py`; `lab/models/__init__.py`; `lab/models/tests/test_gqa.py`; `run_gqa_vs_dense_pilot.py`; full suite 519 passed | current |
| E-4 | Milestone 21: compilers/kernels/hardware module — roofline model, matmul FLOPs/bytes helpers, naive vs blocked matmul mocks, `measure_matmul` best-of-N timing, `KernelSpecializationGate` (adopt only on measured speedup > threshold), `benchmark_matmul_kernels` | verified | `lab/hardware/__init__.py`; `lab/hardware/tests/test_hardware.py` (15 tests) | current |
| E-5 | Milestone 20: compression — INT8 quantized linear layer, KV-cache compression, compression sweep roofline-agnostic | verified | `lab/compression/` (16 tests at milestone 20) | current |
| E-6 | Milestone 19: retrieval/tools/agents — tool registry, shingle retriever, agent loop | verified | `lab/retrieval/` (13 tests at milestone 19) | current |
| E-7 | Milestone 18: post-training/alignment — SFT, DPO, KL reward, best-of-N | verified | `lab/alignment/` (12 tests at milestone 18) | current |
| E-20 | Milestone 31: end-to-end post-training/alignment milestone — SFT/DPO/KL-regularized reward training on synthetic in-memory preference pairs across seeds; best-of-N baseline control; multi-seed mean/std/CI95 aggregation; sealed fingerprint; tamper-evident registry row | verified | commit `03a6e5d` + `3bd6b19`; `lab/alignment/tests/test_alignment_milestone.py` (21 tests); full suite 218 passed on `main` | current |
| E-21 | Milestone 32: end-to-end reasoning/test-time compute milestone — AdaptiveDepthWrapper per-token early exit vs matched full-depth baseline; SelfConsistency aggregation; determinism; parameter accounting; sealed fingerprint; tamper-evident registry row | verified | commit `72effe1` + `f18cf1d`; `lab/models/tests/test_test_time_compute_milestone.py`; full suite 228 passed on `main` | current |
| E-22 | Milestone 33: end-to-end inference/KV-cache milestone — cached prefill+decode logits match full recomputation; KV memory bounded by max_seq and independent of prompt length; generate determinism; parameter accounting; sealed fingerprint; tamper-evident registry row | verified | commit `d659ed9` + `258e1f1`; `lab/models/tests/test_inference_kvcache_milestone.py`; full suite 235 passed on `main` | current |
| E-23 | Milestone 34: end-to-end safety milestone — prompt-injection and data-poisoning canary detectors with per-class true-positive/false-positive pass rates on labeled synthetic canaries; sealed fingerprint; tamper-evident registry row | verified | commit `9a0dc0e` + `f08bda1`; `lab/safety/canaries.py` + `lab/safety/tests/test_safety_milestone.py` (7 tests); full suite 242 passed on `main` | current |
| E-24 | Milestone 35: end-to-end deployment/governance milestone — versioned offline inference API contract (schema version, request/response shape, version-mismatch rejection); deterministic local server on synthetic token ids; sealed fingerprint; tamper-evident registry row | verified | commit `d25de5e` + `0259b38`; `lab/deployment/contract.py` + `lab/deployment/server.py` + `lab/deployment/tests/test_deployment_contract.py` (14 tests); full suite 256 passed on `main` | current |
| E-8 | Milestone 17: distributed training — data-parallel all-reduce simulation | verified | `lab/distributed/` (8 tests at milestone 17) | current |
| E-9 | Milestone 16: cross-platform CI — `.github/workflows/ci.yml` lab-tests job on ubuntu+windows | verified | `.github/workflows/ci.yml` | current |
| E-10 | Milestone 15: experiment harness — `lab/experiment.py`, hashed artifacts, registry row, independent replay | verified | `lab/experiment.py`; `lab/tests/test_experiment.py` (4 tests at milestone 15) | current |
| E-11 | Gate 1 synthetic determinism: two independent processes, same seed/config, identical loss curve (max abs diff <= 5e-6); different seed diverges | verified | commit `32e3f50`, run `46732696720`; delta 0.0, weights identical, seed effect 0.4307 | historical (referenced by GRADES.md SP-2) |
| E-12 | v9 character pilot: dense P0, recurrent/attention P1, local/global P1-LA; 44 tests + 137 artifact checks passed; P1 beat P0 on test NLL/accuracy but lost to smoothed bigram baseline; usefulness not established | verified + rejected | `experiments/v9_character_pilot/` (44 tests, 137 checks); `TRAINING_PILOT_REPORT_v9.md` | current (pilot concluded) |
| E-13 | V11 local n-gram adapter prototype: causal hashed n-gram buckets, sigmoid-gated projected residual; 29 synthetic tests passed; untrained, no quality/efficiency evidence, not a reproduction of missing historical V11 source | verified (tests only) / hypothesis (quality claim) | `experiments/v11_prototypes/local_ngram_adapter.py`; `tests/test_local_ngram_adapter.py` (29 tests) | current (untrained) |
| E-14 | Prior art review: token-wise residual gating/adaptive depth and hashed n-gram memory have direct prior art (Token-Selective Attention paper `tsa_2605`; context-aware residual injection) | paper_claim / established | `docs/research/PRIOR_ART_DYNAMIC_COMPUTE_AND_NGRAM_2026-11-19.md` | current |
| E-15 | Dynamic-compute session: ACT-style iterative refinement, token-selective attention, teacher-supervised value-of-computation routing, pair/N-gram adapters explored; Python routing overhead outweighed CPU savings; per-token causal routing retained; sequence-global top-k rejected (future leakage); pair/N-gram adapter beat parameter-matched wider FFN on small character corpus across 3 seeds (domain-limited, not a general accuracy claim) | session-reported (raw artifacts absent) | `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md`; `CURRENT_STATUS_2026-11-19.md` | session-reported |
| E-16 | Threat model exists | verified (doc) | `docs/security/THREAT-MODEL.md` | current |
| E-17 | Grade requirements matrix (space/military/enterprise): SP-1, SP-2, SP-3, SP-4, SP-5, SP-6, SP-7, ML-1, ML-2, ML-3, EN-2, EN-6 TESTED; remaining PENDING or OUT_OF_SCOPE; no grade may be claimed without its suite passing on current commit | established (policy) | `docs/requirements/GRADES.md` | current |
| E-18 | No kernel speedup claim is made for `blocked_matmul`; adoption gated on measured speedup; no measured gain yet justifies a specialized kernel/runtime path | hypothesis (not yet justified) | `lab/hardware/__init__.py` (gate docstring); `test_hardware.py` real-timing smoke run | current |
| E-19 | No claim of novelty or superiority for any architecture in this lab; every proposal requires independent comparison with current, appropriate baselines before such a claim | policy | `docs/requirements/GRADES.md` claim policy | current |

## Negative results preserved

- N-1: Blocked matmul (pure-Python tiled torch.mm) is a reference mock, not an optimized kernel; on CPU with small torch.mm calls overhead may dominate — the gate measures, never assumes. No adoption decision has been made yet.
- N-2: v9 P1 improved over P0 on the tiny character corpus but was beaten by a smoothed bigram baseline; usefulness not established. Not a general language-model result.
- N-3: Pair/N-gram adapter result is domain-limited (small character corpus, 3 seeds); not sufficient to claim general accuracy gains.
- N-4: V11 dynamic-compute source/checkpoints/raw metrics are absent; session-reported metrics cannot be repeated from this snapshot and are not represented as verified.
- N-5: M-26 measured blocked_matmul on the local CPU runner: speedups 0.42x / 0.09x / 0.05x at 64/128/256, all below the 1.10x adoption threshold → `keep_naive_baseline`. No specialized kernel/runtime path adopted; the pure-Python blocked matmul is a reference mock whose Python-loop overhead dominates on this runner.

## Blocked items

- B-1: Dataset rights gate CLOSED — no corpus training/evaluation until an authorized human approves a specific immutable revision.
- B-2: No CUDA available locally (CPU-only, torch 2.15.0+cpu); GPU-dependent latency/throughput/KV-cache measurements cannot run locally.
- B-3: Space/military/enterprise grades beyond SP-2 require radiation-hardened silicon, MIL-STD qualification, DO-178C/ECSS audits, export classification, third-party certification — none available in this repo; all marked OUT_OF_SCOPE in GRADES.md.
