# Executable roadmap — LLM Architecture Laboratory

**Date:** 2026-12-02  
**Branch:** `main` (HEAD `0259b38`, milestones 30-35 just pushed)  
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

## Milestone 26 — NOT DONE (pending)

Kernel adoption only on measured gain: run `benchmark_matmul_kernels` on the named runner, record environment, adopt or reject via `KernelSpecializationGate`, record `KernelDecision` row. No specialized kernel/runtime path unless measured gains justify it.

## Milestone 27 — DONE (this commit)

Evidence matrix + roadmap sync cadence: `docs/research/EVIDENCE_MATRIX_2026-12-02.md` and this roadmap regenerated with current date; completed milestones marked DONE with commit SHAs.

## Milestone 28 — PARTIAL (ci.yml exists; ubuntu tests pass locally)

Cross-platform CI: `.github/workflows/ci.yml` lab-tests job configured for ubuntu+windows; ubuntu tests pass locally (253 passed). Windows CI cannot be verified locally (no Windows runner); document as a gap rather than claiming green.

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

## Milestone 31+ — next: extend lifecycle coverage

**Status:** M-31 through M-35 are not all DONE. M-31, M-32 and M-33 have no entries, commit SHAs, or descriptions in this roadmap. M-26 is NOT DONE (pending) and M-28 is PARTIAL (Windows CI unverified). The next milestone to execute is M-26 (kernel adoption on measured gain), per line 88.

**Goal:** extend coverage per the full lifecycle, one small milestone at a time.  
**Rule:** each milestone must (a) use synthetic data only while the gate is CLOSED, (b) add tests, (c) verify reproducibility, (d) commit+push on fast-forward `main`, (e) update the evidence matrix and roadmap. No empty plans, stubs, or TODOs shipped as features.

**Candidate milestones (pick one at a time):**
- M-26 — kernel adoption only on measured gain (NOT DONE, pending) — see Milestone 26 above.
- M-31 through M-35 — not defined; no commit SHAs or descriptions. Either assign each a commit/scope or remove from the candidate list.

## Gates (never bypassed)

| Gate | Condition | Enforced by |
|------|-----------|-------------|
| Dataset rights | No corpus downloaded/materialized/trained/evaluated until exact revision, source-level provenance, licence/terms, privacy and intended-use rights independently reviewed and explicitly approved by an authorized human | `dataset_rights_gate.py` (fail-closed) + human sign-off |
| Compute baseline | Scale training only after rights, compute, baseline, safety and reproducibility gates pass | milestone exit criteria |
| Novelty | Never claim "state of the art" without independent comparison against current, appropriate baselines | evidence matrix + claim policy (GRADES.md) |
| History | Never reset, clean, overwrite, force-push, or discard uncommitted/verified work; `main` fast-forward only | git workflow |

## How to execute

Pick the next undone milestone (currently M-26). Implement, test, lint, security-check, verify reproducibility, update `SHA256SUMS.txt`, commit with a milestone message, rebase+push fast-forward to `origin/main`, then update this roadmap and the evidence matrix with the new date and commit SHA. Repeat.
