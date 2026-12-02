# Executable roadmap — LLM Architecture Laboratory

**Date:** 2026-12-02  
**Branch:** `main` (HEAD `5a36ec6`, milestone 21 just pushed)  
**Status:** proposed; each milestone is a small, verifiable commit. No milestone trains or evaluates on a corpus while the dataset rights gate is CLOSED.  
**Constraint:** synthetic/in-memory data only until rights gate opens; no global installs; fast-forward-only `main`; no force-push; commit+push each verified milestone.

## Milestone 21 — DONE (pushed)

**Commit:** `5a36ec6` `feat(lab/hardware): roofline model, kernel mocks, specialization gate (milestone 21)`  
**What:** `lab/hardware/` — roofline model, matmul FLOPs/bytes helpers, naive vs blocked matmul mocks, `measure_matmul`, `KernelSpecializationGate`, `benchmark_matmul_kernels`; 15 tests.  
**Verification:** full suite 249 passed; committed blob SHA-256s match `SHA256SUMS.txt`; pushed to `origin/main`.

## Milestone 22 — next: lint + security sweep + reproducibility re-verification

**Goal:** make the repo self-checking after milestone 21; prove nothing regressed.  
**Work:**
1. Add a repo lint/security check step if not present (Python-level: importability of all `lab/` modules, no obvious secrets, no network in test imports). Reuse existing `lab/security/` threat-model guard.
2. Re-run full suite on the post-merge HEAD: `pytest -q lab/ experiments/harness/tests experiments/v11_prototypes/tests -q` must equal the pre-merge count (249) or increase only by new tests.
3. Re-verify every committed blob SHA-256 against `SHA256SUMS.txt` via `git show HEAD:<path> | sha256sum`.
**Exit criteria:** suite green, manifest consistent, commit+pushed to `origin/main`.

## Milestone 23 — config/manifest versioning audit

**Goal:** confirm every `lab/` module and experiment has a versioned config/manifest consistent with the reproducibility design.  
**Work:**
1. Audit `lab/config.py`, `lab/registry.py`, `experiments/REGISTRY.md` for: version field, config hash, pinned dependency list, artifact hash recording.
2. Document any gaps as `GAP` rows (do not invent fixes); propose one concrete fix per gap as a follow-up milestone.
**Exit criteria:** audit doc committed; gaps listed with IDs; no claim of completeness where unverified.

## Milestone 24 — dense/statistical baseline on synthetic data

**Goal:** establish the first matched resource-control baseline for quality–safety–efficiency.  
**Work:**
1. Tiny dense model trained on synthetic in-memory tokens (fixed seed, fixed config).
2. Multi-seed CI95 over quality metric (perplexity on held-out synthetic domain) with matched compute budget across seeds.
3. Held-out domain split + sealed test fingerprint (test used once).
**Exit criteria:** training run reproducible across seeds (delta tolerance per SP-2 pattern), CI95 reported, negative/positive results both preserved, no corpus used.

## Milestone 25 — ablation matrix for one architecture choice

**Goal:** run one controlled ablation (e.g. dense vs linear-attn mixer at matched param count) and record the decision.  
**Work:**
1. Matched resource controls (same param count, same steps, same seed set).
2. Multi-seed confidence intervals; held-out domain; sealed test.
3. Decision recorded: adopt/reject with measured evidence; rejected approaches preserved (never deleted).
**Exit criteria:** ablation committed with results; evidence matrix updated with verified/hypothesis/rejected rows.

## Milestone 26 — kernel adoption only on measured gain

**Goal:** apply the milestone-21 gate concretely.  
**Work:**
1. Run `benchmark_matmul_kernels` on the named runner; record environment (CPU, thread count, torch version).
2. If measured speedup > threshold → adopt with `KernelDecision` recorded; else keep baseline and record the negative result.
3. No specialized kernel/runtime path unless measured gains justify it.
**Exit criteria:** gate decision committed as a `KernelDecision` row; evidence matrix row E-18 updated.

## Milestone 27 — evidence matrix + roadmap sync cadence

**Goal:** keep specs, decisions, risks and docs synchronized.  
**Work:**
1. Regenerate `EVIDENCE_MATRIX_*.md` and `EXECUTABLE_ROADMAP_*.md` with current date after every milestone.
2. Move completed milestones to DONE with commit SHAs; add new next milestones; preserve negative results.
**Exit criteria:** both docs dated within one milestone of HEAD; no stale "DONE" claims.

## Milestone 28 — cross-platform CI + offline gate hardening

**Goal:** CI runs on ubuntu+windows; offline operation enforced; secrets scan.  
**Work:**
1. Confirm `.github/workflows/ci.yml` lab-tests job passes on both platforms for the current tree.
2. Offline guard: tests must not attempt network; secrets scan CI step.
**Exit criteria:** CI green on both platforms; offline guard test passes.

## Milestone 29 — measurement suite (latency/throughput/memory/KV/energy/cost)

**Goal:** measured, not assumed, resource envelope (SP-6, EN-3 pattern).  
**Work:**
1. Prefill/decode latency/throughput, memory/KV-cache bounds on the named CPU runner.
2. Cost per 1M tokens = (runner $/min × measured minutes) with inputs disclosed.
3. No target claimed before measured; results published in `docs/PERFORMANCE.md` style.
**Exit criteria:** benchmark committed; numbers labelled with runner/hardware; no unverified target.

## Milestone 30 — grade-readiness audit (SP/ML/EN)

**Goal:** assess which space/military/enterprise grade requirements are testable now vs OUT_OF_SCOPE.  
**Work:**
1. Walk `docs/requirements/GRADES.md` rows; mark each `TESTED` (suite passes on current commit), `PENDING` (test to write), `GAP` (known unmet with reason), or `OUT_OF_SCOPE`.
2. Do not claim any grade; only report which tests exist and pass.
**Exit criteria:** audit doc committed; no grade claimed.

## Milestone 31+ — post-training/alignment, reasoning/test-time compute, inference, compression, safety, deployment

**Goal:** extend coverage per the full lifecycle, one small milestone at a time.  
**Rule:** each milestone must (a) use synthetic data only while the gate is CLOSED, (b) add tests, (c) verify reproducibility, (d) commit+push on fast-forward `main`, (e) update the evidence matrix and roadmap. No empty plans, stubs, or TODOs shipped as features.

## Gates (never bypassed)

| Gate | Condition | Enforced by |
|------|-----------|-------------|
| Dataset rights | No corpus downloaded/materialized/trained/evaluated until exact revision, source-level provenance, licence/terms, privacy and intended-use rights independently reviewed and explicitly approved by an authorized human | `dataset_rights_gate.py` (fail-closed) + human sign-off |
| Compute baseline | Scale training only after rights, compute, baseline, safety and reproducibility gates pass | milestone exit criteria |
| Novelty | Never claim "state of the art" without independent comparison against current, appropriate baselines | evidence matrix + claim policy (GRADES.md) |
| History | Never reset, clean, overwrite, force-push, or discard uncommitted/verified work; `main` fast-forward only | git workflow |

## How to execute

Pick the next undone milestone (currently 22). Implement, test, lint, security-check, verify reproducibility, update `SHA256SUMS.txt`, commit with a milestone message, rebase+push fast-forward to `origin/main`, then update this roadmap and the evidence matrix with the new date and commit SHA. Repeat.
