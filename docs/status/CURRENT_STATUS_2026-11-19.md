# Current status — 2026-11-19 (HISTORICAL — see note below)

> **⚠️ This document is a historical snapshot from 2026-11-19.** It describes the
> repository state at that date and contains outdated claims (e.g. "CUDA
> unavailable," "PyTorch 2.10.0+cpu," dataset-rights gate CLOSED). It must not
> override the actual implementation. For the current validated state, see
> `docs/research/RESEARCH_SATURATION_REPORT_2026-12-04.md` (updated 2026-12-06)
> and `docs/research/EVIDENCE_MATRIX_2026-12-02.md` (updated 2026-12-06).
>
> Current state as of 2026-12-06:
> - GPU available (RTX 3050 Laptop, 4 GB VRAM, torch 2.5.1+cu121); real-corpus
>   GPU training verified on TinyStories rev `f54c09fd` (E-34, E-35)
> - Dataset-rights gate OPEN for TinyStories rev `f54c09fd` only
> - Full test suite: 533 passed, 2 pre-existing licence-allowlist failures
>   (not regressions)
> - Canonical commit: `1a25c26` on `origin/main`

## Executive state

The latest complete design document recovered is **SOTA LLM Architecture v10**. The runnable model-training/evidence baseline is the **v9 miniature character-model pilot**. A small, newly authored V11 research prototype for hashed local n-gram memory has since been added under `experiments/v11_prototypes/`; it passes synthetic unit tests but is untrained and has no quality or efficiency evidence. The original V11 dynamic-computation implementation, checkpoints and raw result artifacts remain unrecovered; only the conversation-level experiment record is available for that work.

The repository is therefore a **research and handoff snapshot**, not a complete V11 implementation repository and not a trained official LLM.

## Artifact-backed facts

| Area | State | Evidence location |
|---|---|---|
| Architecture research | Complete v10 specification present | `docs/architecture/SOTA_LLM_Architecture_v10.md` |
| Architecture history | v3–v9 documents, audits and changelogs present | `history/` |
| v9 example models | Dense P0, recurrent/attention P1 and local/global P1-LA code is present | `experiments/v9_character_pilot/train_pilot.py` |
| v9 data tooling | Immutable-revision exporter and split-manifest validation code present | `experiments/v9_character_pilot/prepare_hf_dataset.py` |
| v9 pilot results | Checkpoints, logs, metrics and source-identified repeat artifacts present | `experiments/v9_character_pilot/results/` |
| v9 tests | **44 passed** during this packaging session | `experiments/v9_character_pilot/test_*.py` |
| v9 artifact verification | **137 checks passed** during this packaging session | `experiments/v9_character_pilot/verify_pilot_artifacts.py` |
| v9 fresh repeat | Six source-identified runs completed 2026-11-19 07:52:46 UTC (two seeds × three profiles, 500 steps/run); metrics match the archived aggregate | `experiments/v9_character_pilot/results/pilot_results.json` |
| New V11 local-memory prototype | 13 synthetic-tensor unit tests passed locally; untrained and not a reproduction of the missing V11 code | `experiments/v11_prototypes/` |
| User inputs | v2 baseline text and ideas compilation preserved | `inputs/` |

## v9 pilot interpretation

The v9 pilot trained tiny character-level neural candidates from a 29,926-byte Tiny Shakespeare excerpt retrieved from a public GitHub blob. P1 modestly improved test NLL/accuracy relative to dense P0, but had materially lower CPU throughput and was beaten by a smoothed bigram baseline. The report concludes feasibility demonstrated, usefulness not established.

The full upstream text and other datasets were not downloaded in that experiment. The excerpt’s training-use rights remain pending. Refer to `experiments/v9_character_pilot/TRAINING_PILOT_REPORT_v9.md` and `NOTICE.md`.

## Dynamic-computation session findings (conversation-reported)

The subsequent session explored ACT-style iterative refinement, token-selective attention, teacher-supervised value-of-computation routing and pair/N-gram representation adapters. Several designs reduced abstract compute steps, but Python-level routing overhead outweighed the savings on CPU. Per-token causal routing was retained; sequence-global top-k routing was rejected due future leakage.

A pair/N-gram adapter was reported to beat a near-parameter-matched wider FFN on the small character corpus across three seeds. This is promising but domain-limited and not sufficient to establish general language-model accuracy gains.

Exact details, failed runs, evaluation corrections and the evidence limitations are recorded in `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md`.

## Recovery boundary and missing artifacts

The working directory at packaging time contained only three files in the prior `llm-architecture-research-v11/` folder: `README.md`, `HANDOFF.md` and `DATA_NOTICE.md`. Their described `src/`, `tests/`, `scripts/`, `data/results_*` and `docs/EXPERIMENTAL_REVIEW_V11.md` content was not present. No V11 dynamic model source, ACT/V.O.C. checkpoints, raw per-seed JSON/CSV metrics or validator scripts were recovered from the conversation file inventory either.

The old generated handoff drafts are preserved in `history/session_handoffs/` for traceability, but they are superseded where they describe missing files or claim tests that cannot be repeated from this snapshot. Their reported V11 test counts are not represented as verified here.

## Infrastructure and publication blockers

- Local execution: Python 3.12.14, PyTorch 2.5.1+cu121 with CUDA; RTX 3050
  Laptop GPU available (4 GB VRAM). **OUTDATED: this section reflects the
  2026-11-19 state when CUDA was unavailable. Current state: GPU training
  verified (see warning banner above).**
- Note: `train_pilot.py` does not implement `--help`; invoking it starts its full six-run experiment and overwrites files under `results/`. This behaviour was observed during packaging and is documented; do not run it casually.
- Remote Hugging Face Jobs attempt returned HTTP 402 Payment Required; no paid job was created.
- GitHub publication is complete. The branch was rechecked at `c3b6df779becdd7dcc58e776e1f6cd7f672e2739` before the current research update.
- The published `main` tree was verified against the supplied Git bundle by root Git tree object ID. The matching pre-update root tree SHA was `610f38e65b8e9042b39f7ca548c79a6197c12f6f` and contained 145 tracked entries; the publication/correction commit preserves the original five-commit history.
- GitHub reports the repository as public. This conflicts with the conservative recommendation in `PUBLISHING.md` while redistribution rights remain unresolved; private visibility is recommended until human review is complete.
- The separate `shreyashjagtap157/Dynamic-Neural-Computing` project was not modified.

## Status labels

- **Artifact-verified:** files exist here and their checks were run during packaging.
- **Session-reported:** results were stated in the conversation but their exact raw artifacts are absent here.
- **Not demonstrated:** no experiment or external validation supports the claim.
- **Blocked:** current compute, data rights, network or publishing capability prevents completion.

## Repository synchronization verification — 2026-11-19

The published `main` tree has been compared with the supplied Git bundle by root Git tree object ID. The matching tree SHA is stronger than a filename-only comparison: it identifies the same complete tree of paths, modes and blob object IDs. The local verification run also reported 145/145 SHA-256 manifest entries passing, 44/44 v9 tests passing, and 137/137 pilot artifact checks passing. These checks do not validate the absent V11 dynamic-compute implementation or clear third-party data rights.

## Prior-art review — 2026-11-19

A repository-level literature review was added at `docs/research/PRIOR_ART_DYNAMIC_COMPUTE_AND_NGRAM_2026-11-19.md`. It identifies direct prior art for token-wise residual gating/adaptive depth (including a paper explicitly named Token-Selective Attention) and hashed n-gram memory with context-aware residual injection. Accordingly, the earlier session label is retained historically as `session_tsa`; new artefacts must distinguish it from the paper's `tsa_2605` method. Pair/N-gram work remains the first reproduction hypothesis but is not treated as a broad novelty claim.

The experiment plan now requires statistical n-gram and matched neural controls, validation-only selection and one sealed test evaluation, held-out complexity/length generalization, routing stability and budget reliability, and safety evaluation separated between prompt prefill and answer generation. These are documented gates. A new standalone hashed n-gram adapter prototype is now present and has passed 13 synthetic tests; it is not trained, does not reproduce the missing historical V11 source, and supplies no model-quality or efficiency evidence. Original V11 source/checkpoints/raw manifests remain absent, so the session metrics are still session-reported.


## Prototype implementation and validation update — 2026-11-19

The new `experiments/v11_prototypes/local_ngram_adapter.py` prototype computes causal hashed n-gram buckets from token prefixes and injects the looked-up representation through a context-dependent sigmoid gate and projected residual. It includes input/domain checks and handles empty sequences. The companion `audit_ngram_collisions.py` utility measures complete n-gram type collisions by order and estimates table, gradient and Adam-moment storage from a caller-supplied token-ID file; it stores unique n-grams in memory and is therefore intended for pilot-scale audits. The caller must provide already-causal hidden states; this module does not establish causality of the upstream network.

Validation performed locally against an uploaded-bundle checkout:
- Prototype tests: **29 passed**.
- Collision/storage audit tests: included in the 29-test prototype suite; the audit tool has not yet been run against a corpus.
- Dataset rights gate: 10 tests cover approved/pending states, per-source licence evidence, intended-use restrictions, immutable revisions and privacy-review requirements. The tool only validates attestations and fails closed by default.
- Existing v9 regression tests: **44 passed**.
- Existing v9 artifact verifier: **137 checks passed**.
- Environment: Python 3.13.5, PyTorch 2.10.0+cpu, pytest 9.0.2.
- No corpus training, checkpoint creation, dataset collision-rate measurement, latency benchmark, or hardware optimization was performed. The collision-audit utility has only synthetic unit-test coverage so far.

GitHub Actions run `44539198024` completed successfully on commit `bc56c68d12f083a2ad025761d5905950f69d1fbb`: the 19-test V11 prototype suite, 44-test v9 regression suite, 137-check v9 artifact verifier, checksum verification and dataset-exporter CLI check all passed. The workflow refreshed the manifest and advanced `main` to `113c4f8e132a2dd6ab7e735152894034a20addb0`. At that verified head, `SHA256SUMS.txt` contained 154 entries including the adapter, collision audit and tests.


## Dataset rights review — 2026-11-19

A preliminary source-card/licence review is recorded in `docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md`. It assessed TinyStories, WikiText, Open License Corpus/PubText, CuratedCorpus-5B and Kyoto-Corpus. None is approved for this project yet; no candidate was downloaded or trained on. TinyStories is tagged CDLA-Sharing-1.0; WikiText lists CC-BY-SA-3.0/GFDL; OLC's top-level Apache metadata coexists with source-specific CC-BY-SA subsets, a train-only repository split and an explicit residual-PII warning; CuratedCorpus-5B and Kyoto need stronger source-level rights/provenance checks. This is preliminary due diligence, not a legal opinion.


## Dataset rights preflight — 2026-11-19

Added `experiments/v11_prototypes/dataset_rights_gate.py` and a pending JSON manifest template. The preflight requires a full dataset commit SHA, hashes of the dataset-card/terms snapshots, per-included-source immutable identifiers and licence-evidence hashes, an approved reviewer/use record, and a separate approved privacy review. Its output is explicitly `ATTESTATIONS_PRESENT_FOR_REQUESTED_USE`, not legal clearance. The default template is pending and must fail closed. Local tests for this gate: 10 passed; total V11 prototype tests: 29 passed. The checker does not fetch datasets or validate the truth of human attestations.


## Latest GitHub Actions verification — 2026-11-19

The rights-preflight commit `9c3326272613465ed904bf1cfbf9095c94dc54a4` completed GitHub Actions run **44542481592** with conclusion `success`. The workflow ran the full `experiments/v11_prototypes/tests` directory (29 tests), the v9 regression suite (44 tests), v9 artifact verification (137 checks), regenerated and verified the SHA-256 manifest, and checked the dataset-exporter help path. The checksum bot advanced `main` to `5b00e36aba6c69d7ca2ad1403952412a0ceabad0`; at that head the manifest contains **158 file entries**. These automated tests verify code and archived artifacts; they do not approve a dataset, train a model or reproduce the missing historical V11 runs.

---

## Post-snapshot milestones — 2026-12-04 (authoritative update)

The repository has advanced past the 2026-11-19 snapshot on local `main` (not yet pushed to `origin`; push requires authorization per §20). This section records committed work after that snapshot. It does not override the historical findings above, which remain preserved.

| Milestone | Commit | State | Evidence |
|---|---|---|---|
| Restore lab test suite to green (fix experiment.py registry-chain ordering; register default telemetry health checks; fix test import) | `9e8beec` | green | `pytest -q lab/ experiments/harness/tests experiments/v11_prototypes/tests` → **493 passed, 0 failed** |
| Trainable hybrid decoder + matched dense/hybrid pilot (§4.3 mixers schedule, §5.3 `build_model()`, 14 new tests, pilot script) | `5641860` | green | `lab/models/hybrid_decoder.py`, `lab/models/__init__.py`, `lab/models/tests/test_hybrid_decoder.py`, `run_hybrid_vs_dense_pilot.py`; **507 passed, 0 failed** full suite; pilot dense val_loss 1.3518 (26,368 params) vs hybrid val_loss 1.3547 (27,360 params) on matched synthetic corpus — no superiority claim (§5.4) |
| M-26 kernel adoption on measured gain (keep naive baseline; blocked-matmul speedups 0.42x/0.09x/0.05x all below 1.10x threshold) | `d2e717c` | green | `run_matmul_kernel_decision.py`, `results/kernel_decision_2026-12-04.json`, `lab/hardware/tests/test_hardware.py` M-26 tests; hardware env recorded, no specialized kernel adopted |
| GQA operator pilot matched vs dense control (§4.5 / §11.3) — GQADecoder, `build_model` "gqa" family, 10 tests; dense val_loss 1.3516 (26,368 params) vs GQA val_loss 1.3493 (23,168 params), registry chains valid | `950b074` | green | `lab/models/dense.py`, `lab/models/__init__.py`, `lab/models/tests/test_gqa.py`, `run_gqa_vs_dense_pilot.py`; **519 passed, 0 failed** full suite — no superiority claim (§5.4) |
| MLA operator pilot matched vs dense control (§4.5 / §11.3) — MLADecoder, `build_model` "mla" family, 10 tests; dense val_loss 1.3516 (26,368 params, 128 KV bytes/position) vs MLA val_loss 1.3387 (25,216 params, 32 KV bytes/position), registry chains valid, 4x smaller KV cache | `23a738e` | green | `lab/models/dense.py`, `lab/models/__init__.py`, `lab/models/tests/test_mla.py`, `run_mla_vs_dense_pilot.py`; **529 passed, 0 failed** full suite — no superiority claim (§5.4) |
| M-31 multi-seed attention-mixer ablation (§4.5 / §11.3) — dense vs GQA vs MLA at matched dims, 5 seeds each with repeated seed 7 for Gate 1 reproducibility, CI95 reported; dense val_loss=1.3476 ± 0.0377 CI95[1.3146, 1.3807] (26368 params), GQA val_loss=1.3384 ± 0.0249 CI95[1.3166, 1.3603] (23168 params), MLA val_loss=1.3289 ± 0.0264 CI95[1.3058, 1.3520] (25216 params); all registry chains valid; no superiority claim (§5.4) | M-31 | green | `run_m31_mixer_ablation.py`; **529 passed, 0 failed** full suite — no superiority claim (§5.4) |
| M-33 dataset-rights manifest preparation (§6.3) — pending manifest for Salesforce/wikitext wikitext-2-raw-v1; valid-format placeholder SHAs marked pending computation; all review statuses "pending"; gate correctly rejects it (fail closed: `rights_review.status: must be 'approved'`) | M-33 | green | `datasets/manifests/pending/salesforce-wikitext-wikitext-2-raw-v1/manifest.json`; `experiments/v11_prototypes/tests/test_dataset_rights_gate.py` (M-33 test); **535 passed, 0 failed** full suite — gate remains CLOSED |
| Real-corpus GPU training on TinyStories (§5.4 feasibility, no superiority claim) — dense decoder (d_model=192, n_layer=4, n_head=6, block_size=256, batch_size=32) on approved roneneldan/TinyStories revision f54c09fd (360k train / 40k val chars); device=cuda, max GPU util 99%, max temp 63 °C (under 80 °C safety cap), val_loss 4.348 → 2.241 across seeds 7/8 (repeated seed rejoins at 2.240 after pause/resume at step 100), params 1,842,048, VRAM peak 749.87 MB / 4096 MB, host data RAM ~8 MB (under 512 MB budget), registry_chain_valid=true, pause/resume verified; CPU training refused (`LAB_REQUIRE_GPU=1`, `require_gpu` config; 2 logical cores, below-normal priority) | GPU-1 | green | `run_real_corpus_tinystories.py`; `lab/train/run.py`; `gpu_smoke.py` (Stage A: GPU matmul 14.5× CPU); `runs/real-corpus/seed_7.json`, `seed_8.json`, `registry.jsonl`; run record `environment.device=cuda` | current |

Notes:

- `lab/` now contains alignment, compression, deployment, distributed, hardware, models, retrieval, safety, security and train modules in addition to the v9 pilot and v11 prototypes described above.
- The dataset rights gate is **OPEN** for roneneldan/TinyStories revision `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` (human-approved, CDLA-Sharing-1.0, ~1.94 GB materialized under 5 GB). All other gates remain CLOSED; training and evidence above uses this approved corpus only.
- **EN-5 (Operability) is now TESTED** — `lab/train/resume.py` SIGTERM graceful shutdown writes a resumable checkpoint; `lab/train/tests/test_resume.py` (incl. `test_sigterm_graceful_shutdown_writes_resumable_checkpoint`) passes; recorded in `docs/requirements/GRADES.md`.
- **EN-3 (Cost transparency) is now TESTED** — `lab/hardware/__init__.py` (`cost_per_1m_tokens`); `lab/hardware/tests/test_hardware.py` verifies the formula using measured decode throughput (185.40 tokens/s) and an example runner rate ($0.10/min); `docs/PERFORMANCE.md` records the cost reference; recorded in `docs/requirements/GRADES.md`.
- **EN-4 (Observability) is now TESTED** — `lab/telemetry.py` (structured JSON `TelemetryEvent`, Counter/Gauge/Histogram metrics, `HealthMonitor` + `health_endpoint()`); `lab/tests/test_telemetry.py` (incl. `test_health_endpoint_returns_signal`); recorded in `docs/requirements/GRADES.md`.
- `New Text Document.txt` is an untracked local file and is not part of the repository.

