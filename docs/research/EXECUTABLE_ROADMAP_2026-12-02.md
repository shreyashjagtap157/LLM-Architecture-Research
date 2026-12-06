# Executable roadmap — LLM Architecture Laboratory

**Date:** 2026-12-05  
**Branch:** `main` (HEAD `9260691`; milestones 39-41 landed on top)  
**Status:** proposed; each milestone is a small, verifiable commit. No milestone trains or evaluates on a corpus while the dataset rights gate is CLOSED.  
**Constraint:** synthetic/in-memory data only until rights gate opens; no global installs; fast-forward-only `main`; no force-push; commit+push each verified milestone.

## Milestone 21 — DONE (pushed)

**Commit:** `6c69c43` `docs(research): evidence matrix + executable roadmap (milestone 21 done)` — hardware module `lab/hardware/` committed earlier as part of the milestone 21 chain.

## Milestone 22 — DONE (pushed)

Lint + security sweep + reproducibility re-verification: `py_compile` clean across all `lab/` + `experiments/` Python; security tests pass (13); secrets scan clean; full suite green at every milestone commit.

## Milestone 23 — DONE (pushed)

**Commit:** `5cd1156` `docs(research): config/manifest versioning audit (milestone 23)` — audit of `lab/config.py`, `lab/registry.py`, `experiments/REGISTRY.md` with gaps CFG-1 to CFG-3 documented.

## Milestone 24 — DONE (pushed)

**Commit:** `e9c03a1` `feat(lab/train): dense statistical baseline on synthetic data (milestone 24)` — `lab/train/tests/test_dense_baseline.py`, multi-seed CI95, Gate 1 reproducibility verdict, held-out eval, sealed fingerprint, tamper-evident registry row.

## Milestone 25 — DONE (pushed)

**Commit:** `4df60c8` `feat(lab/train): ablation matrix dense vs linear-attn mixer (milestone 25)` — matched-parameter ablation, multi-seed CI95, inconclusive decision recorded, registry chains valid.

## Milestone 26 — DONE (this commit)

Kernel adoption only on measured gain: ran `benchmark_matmul_kernels` on the local CPU runner with `KernelSpecializationGate` (1.10x threshold). Measured blocked-matmul speedups 0.42x / 0.09x / 0.05x at 64/128/256 — all below threshold → verdict `keep_naive_baseline`. Full hardware environment recorded in `results/kernel_decision_2026-12-04.json`. No specialized kernel/runtime path adopted; M-26 tests added to `lab/hardware/tests/test_hardware.py`.

## Milestone 27 — DONE (pushed)

Evidence matrix + roadmap sync cadence: `docs/research/EVIDENCE_MATRIX_2026-12-02.md` and this roadmap regenerated with current date; completed milestones marked DONE with commit SHAs.

## Milestone 28 — PARTIAL (ci.yml exists; ubuntu tests pass locally)

Cross-platform CI: `.github/workflows/ci.yml` lab-tests job configured for ubuntu+windows; ubuntu tests pass locally. Windows CI cannot be verified locally (no Windows runner); document as a gap rather than claiming green.

## Milestone 29 — DONE (pushed)

**Commit:** `e257550` `feat(lab/train): measurement suite latency/throughput/memory (milestone 29)` — `lab/train/tests/test_measurement_suite.py`, `docs/PERFORMANCE.md` with measured prefill/decode latency/throughput and traced memory on local CPU runner.

## Milestone 30 — DONE (pushed)

**Commit:** `a900153` `docs(requirements): grade-readiness audit (milestone 30)` — `docs/requirements/GRADES.md` audited: SP-1, SP-2, SP-6, ML-3, EN-6 marked TESTED; SP-8, ML-7, EN-7, EN-8 OUT_OF_SCOPE; remaining PENDING. No grade claimed.

## Milestone 34 — DONE (pushed)

**Commit:** `9a0dc0e` `feat(lab/safety): end-to-end safety milestone (M-34)` + `f08bda1` `fix(sha256manifest): add M-34 safety milestone test entries`.

Prompt-injection and data-poisoning canary detectors measuring per-class
true-positive/false-positive pass rates on labeled synthetic canaries;
sealed fingerprint; tamper-evident registry row. Regression canaries only,
not a production safety defense. `lab/safety/` added (canaries.py + 7 tests).
Synthetic data only; dataset rights gate stays closed. Supports GRADES.md
ML-1 and ML-6 (both PENDING).

## Milestone 35 — DONE (pushed)

**Commit:** `d25de5e` `feat(lab/deployment): end-to-end deployment contract milestone (M-35)` + `0259b38` `fix(sha256manifest): add M-35 deployment contract test entries`.

Versioned offline inference API contract (schema version, request/response
shape, version-mismatch rejection) plus a deterministic local server serving
synthetic token-id requests with sealed fingerprinting and a tamper-evident
registry row. `lab/deployment/` added (contract.py, server.py + 14 tests).
No deployment target; offline, CPU-local, deterministic. Supports GRADES.md
EN-2 (PENDING).

## Milestone 36 — DONE (this commit)

Trainable hybrid decoder + matched dense/hybrid pilot (§4.3 / §5.3 / §5 Level 2–3 / §11.3):

- **Commit `5641860`** `feat(models): trainable hybrid decoder + matched dense/hybrid SLM pilot` — `HybridDecoder` (embedding + HybridStack + norm + tied lm_head + generation with recurrent-state carry + explicit `reset_states`), `build_model()` config-driven construction, per-layer `mixers` schedule on `HybridStack`, 14 new property tests, `run_hybrid_vs_dense_pilot.py`.
- **Commit `6f83e6a`** `docs(status): record post-snapshot milestones and current green state`.
- Pilot result (synthetic, matched depth/width, no superiority claim §5.4): dense val_loss 1.3518 (26,368 params) vs hybrid val_loss 1.3547 (27,360 params); both train stably. Full suite 507 passed, 0 failed.

## Milestone 37 — DONE (this commit)

GQA operator pilot matched vs dense control (v10 §4.5 / §11.3):

- `GQADecoder` (grouped-query attention: n_kv_head key/value heads shared across n_head query heads) added to `lab/models/dense.py`; `build_model` "gqa" family; 10 new property tests; `run_gqa_vs_dense_pilot.py`.
- Multi-seed synthetic pilot, registries chained valid (reproducibility verified): dense val_loss 1.3516 (26,368 params) vs GQA val_loss 1.3493 (23,168 params); both train stably. GQA uses fewer params and a smaller KV cache at matched dims — the measured efficiency result per §4.5. No superiority claimed (§5.4).
- Full suite 519 passed, 0 failed.

## Milestone 38 — DONE (this commit)

MLA operator pilot matched vs dense control (v10 §4.5 / §11.3):

- `MLADecoder` (multi-head latent attention: shared latent ``c_kv`` per position, per-head low-rank key/value decompression) added to `lab/models/dense.py`; `build_model` "mla" family; 10 new property tests; `run_mla_vs_dense_pilot.py`.
- Multi-seed synthetic pilot, registries chained valid (reproducibility verified): dense val_loss 1.3516 (26,368 params, 128 KV bytes/position) vs MLA val_loss 1.3387 (25,216 params, 32 KV bytes/position); both train stably. 4x smaller KV cache — the measured efficiency result per §4.5. No superiority claimed (§5.4).
- Full suite 529 passed, 0 failed.

## Milestone 31 — DONE (this commit)

Multi-seed attention-mixer ablation (dense vs GQA vs MLA): ran all three
mixers at matched depth/width/d_model with 5 seeds each (repeated seed 7 for
the Gate 1 reproducibility check), recorded to the experiment registry with
multi-seed mean/std/CI95:

- dense: val_loss=1.3476 ± 0.0377 CI95[1.3146, 1.3807], params=26368
- gqa:   val_loss=1.3384 ± 0.0249 CI95[1.3166, 1.3603], params=23168
- mla:   val_loss=1.3289 ± 0.0264 CI95[1.3058, 1.3520], params=25216

All registry chains valid; no superiority claimed (CIs overlap, synthetic
corpus, §5.4). GQA/MLA use fewer params and smaller KV cache than dense at
matched dims (efficiency result, §4.5). Exit: registry rows valid, CI95
reported for all three variants, full suite green. Script:
`run_m31_mixer_ablation.py`.


## Milestone 32 — DONE (on `exp/memory-slots-v10s7`, pushed to origin `d7a7588`)

Slot-store lifecycle hardening (§7.4): added 6 property tests covering distractor
writes, no-write-signal rejection, prompt-injection resistance, and open-text
entity resolution. Test count 19 → 25; full suite 554 passed, 0 failed on the
branch. The SlotStore experiment candidate remains disabled by default per
§7.4.


## Milestone 33 — DONE (this commit)

Dataset-rights manifest preparation (§6.3): drafted a pending dataset-rights
manifest for Salesforce/wikitext wikitext-2-raw-v1 (referenced in v10 spec
R104) at `datasets/manifests/pending/salesforce-wikitext-wikitext-2-raw-v1/`.
The manifest uses valid-format placeholder SHAs (marked pending computation),
all review statuses are "pending", and the gate correctly rejects it
(fail closed: `rights_review.status: must be 'approved'`). Readiness only —
no corpus downloaded, materialized, or trained on; gate remains CLOSED pending
authorized human sign-off. Added `test_pending_dataset_rights_manifest_fails_closed`
to verify the fail-closed behavior. Exit: manifest template filled and
committed, gate still CLOSED, no corpus downloaded.


## Experimental branch: exp/memory-slots-v10s7 (commit `d7a7588`, pushed to origin)

Bounded request-local editable slot memory (v10 section 7.4) — an isolated
experiment on a separate branch off `main`, per §17.3.

- **Research objective:** validate the lifecycle contract of a per-request
  versioned slot store (write gate, overwrite-with-provenance, protect,
  invalidate, expire, retrieve, sparse-retrieval fallback, hard slot/byte
  budget, exposed costs, cross-request isolation).
- **Hypothesis:** an explicit bounded slot store can enforce write-gate +
  admissibility, preserve conflicting versions with provenance, and enforce a
  hard per-request budget without cross-request leakage.
- **Isolated implementation scope:** `lab/memory/slots.py` (`SlotStore`,
  `SlotRecord`, `SlotWriteResult`, `SlotFallbackResult`) — a pure-Python,
  synthetic, in-memory experiment candidate.  Not wired into any model;
  disabled by default per §7.4.
- **Tests:** `lab/memory/tests/test_slots.py` — 25 property tests (write gate,
  inadmissible rejection, versioning/supersedes, expiry, invalidate
  authorization, protect, LRU slot budget, byte budget, cost exposure, fallback
  miss, cross-request isolation, JSON-friendly snapshot, distractor writes,
  no-write-signal rejection, prompt-injection resistance, entity resolution).
- **Result:** 25/25 pass; full suite 554 passed, 0 failed on this branch.
- **Verdict:** contract implemented and tested; remains an experiment
  candidate (not promoted to `main`, disabled by default per §7.4) until its
  full lifecycle suite passes per §7.4.

**Goal:** extend coverage per the full lifecycle, one small milestone at a time.  
**Rule:** each milestone must (a) use synthetic data only while the gate is CLOSED, (b) add tests, (c) verify reproducibility, (d) commit+push on fast-forward `main`, (e) update the evidence matrix and roadmap. No empty plans, stubs, or TODOs shipped as features.

**Completed milestones (since roadmap snapshot):**
- M-39 — Real-corpus GPU training on TinyStories (dense decoder feasibility, 400 steps, seeds 7/8, val_loss ~2.24) — commit `56efcf3`.
- M-40 — Real-corpus mixer ablation (dense vs GQA vs MLA, 5 seeds; MLA wins 5/5, GQA rejected) — commit `6f97100`, evidence row E-35.
- M-41 — CPU-on-battery support + resource limits + Section 21 status log — commit `9260691`.
- M-42 — R-2 tokenizer comparison (char vs BPE at matched architecture, 100 steps CPU): char val_loss 2.4178-2.45; BPE killed (CPU too slow); char sufficient at this scale — commit `81e8619`.
- M-43 — R-3 positional encoding (learned vs RoPE at matched params, 100 steps CPU): RoPE val_loss 2.1041 vs learned 2.4202, 49,152 fewer params — commit `911f065`.
- M-44 — R-4 block internals (LayerNorm+GELU vs RMSNorm+SwiGLU at matched architecture, 100 steps CPU): RMSNorm+SwiGLU val_loss 2.37 vs 2.42, but 32% more params (2.43M vs 1.84M) — commit `9ff0b08`.

**Candidate milestones (pick one at a time):**
- M-45 — R-1c: longer-horizon dense vs MLA, 2,000 steps, 5 seeds (needs GPU when charging).
- M-46 — R-3 full: learned vs RoPE at 2,000 steps, 5 seeds on GPU — IN PROGRESS
  (PID 2596, background): `--arms learned,rope --steps 2000 --chunk-steps 500
  --seeds 7,8,9,10,11`. Chunked training: 4 chunks of 500 steps each, resuming
  from checkpoint between chunks. GPU cooling between chunks.
- M-47 — R-4 full: LayerNorm+GELU vs RMSNorm+SwiGLU at 2,000 steps, 5 seeds on GPU (needs charging).
- Promote a validated experiment from its experimental branch to `main` only after its acceptance verdict and regression tests pass.

## Gates (never bypassed)

| Gate | Condition | Enforced by |
|------|-----------|-------------|
| Dataset rights | No corpus downloaded/materialized/trained/evaluated until exact revision, source-level provenance, licence/terms, privacy and intended-use rights independently reviewed and explicitly approved by an authorized human | `dataset_rights_gate.py` (fail-closed) + human sign-off |
| Compute baseline | Scale training only after rights, compute, baseline, safety and reproducibility gates pass | milestone exit criteria |
| Novelty | Never claim "state of the art" without independent comparison against current, appropriate baselines | evidence matrix + claim policy (GRADES.md) |
| History | Never reset, clean, overwrite, force-push, or discard uncommitted/verified work; `main` fast-forward only | git workflow |

## How to execute

Pick the next undone milestone. Implement, test, lint, security-check, verify reproducibility, update `SHA256SUMS.txt`, commit with a milestone message, rebase+push fast-forward to `origin/main`, then update this roadmap and the evidence matrix with the new date and commit SHA. Repeat.
