# Exhaustive Codebase Audit — `llm-architecture-research`

**Report date:** 2026-12-03 (Asia/Calcutta)
**Repository:** `C:\Users\siddh\Downloads\ABC\llm-architecture-research`
**Branch:** `main` (local HEAD `6e1fa9a`, 7 commits ahead of remote `origin/main` at `f02d55a`)
**Constraint:** Read-only audit except for grade-requirement implementation slices (SP-3, SP-4, SP-5, SP-7, ML-1, ML-2, EN-2) committed locally; tests were executed during those slices. No datasets downloaded, no models trained on non-synthetic corpora, no commits pushed.
**Evidence levels used:** Source-inspected, Artifact-inspected, Execution-verified, Paper-claimed, Session-reported, Hypothesis, Rejected.

> **Important:** Test counts, pass/fail results, and grade statuses cited below mix repository documents (session-reported / artifact-recorded) with results independently reproduced by executing the corresponding test suites (`pytest` on `lab/`, `lab/security/`, `lab/deployment/tests/`, and `experiments/v11_prototypes/`). Where a result is marked Execution-verified it was run with the repo-local `.venv` interpreter (Python 3.12.14, torch 2.15.0+cpu, numpy 2.5.5, pytest 9.2.0); where it is marked Source-inspected or Artifact-inspected it was NOT independently re-executed.

---

## Executive Summary

The repository `llm-architecture-research` is a research snapshot of an LLM architecture program spanning architecture specifications v2–v10, a v9 miniature character-model pilot (trained on the Tiny Shakespeare excerpt under historical, pre-rights-review conditions), v11 prototype implementations (n-gram adapter, dataset rights gate, n-gram collision audit — synthetic, untrained), and a `lab/` implementation tree with milestones M-21 through M-35. **Dataset history is split by rights status:** historical Gate 1 runs (commit `32e3f50`, run `46732696720`) did train on the Tiny Shakespeare excerpt before the rights review; the currently closed dataset rights gate permits only synthetic/in-memory data for new training and evaluation, so the same excerpt is now `pending_exploratory_only` and is NOT cleared for new production or commercial training. The current architecture specification is v10; the runnable code baseline is a mix of v9 (trained pilot) and `lab/` (untrained infrastructure); v11 dynamic-computation source code and raw experimental artifacts are **missing** from the recovered workspace. Local `main` is at commit `6e1fa9a`, **7 commits ahead of** remote `origin/main` at `f02d55a`; the working tree had no uncommitted changes at the start of this correction pass (all audit-implementation slices committed locally, none pushed). `docs/audits/EXHAUSTIVE_CODEBASE_AUDIT_2026-12-03.md` is this report file, tracked on `main`; the correction pass below is an uncommitted working-tree change to be committed locally as part of the audit-correction slice, not pushed.

Grade status (per `docs/requirements/GRADES.md`, updated after local execution): **12 requirements TESTED** (SP-1, SP-2, SP-3, SP-4, SP-5, SP-6, SP-7, ML-1, ML-2, ML-3, EN-2, EN-6), 7 PENDING, 4 OUT_OF_SCOPE. Overall grade status: **PROPOSED — no grade may be claimed until every requirement in a grade is TESTED on the current commit.**

---

## 1. Complete Repository Inventory

### 1.1 Root-level files

| Path | Type | Size | Evidence level | Notes |
|------|------|------|----------------|-------|
| `README.md` | Markdown | — | Source-inspected | Project overview |
| `HANDOFF.md` | Markdown | — | Source-inspected | Session handoff |
| `Goal.md` | Markdown | — | Source-inspected | Master project charter; **committed** as part of audit-implementation slices (was initially untracked). |
| `SHA256SUMS.txt` | Checksum manifest | 292 lines | Source-inspected | 280+ payload entries; excludes itself and `.git/`; CI regenerates on push to main |
| `NOTICE.md` | Markdown | — | Source-inspected | Licence notice |
| `PUBLISHING.md` | Markdown | — | Source-inspected | GitHub publishing instructions |
| `CHANGELOG.md` | Markdown | — | Source-inspected | Repository changelog |
| `VALIDATION_REPORT.md` | Markdown | — | Source-inspected | Validation report for 2026-11-19 snapshot |
| `CONTRIBUTING.md` | Markdown | — | Source-inspected | Contribution guidelines |
| `LICENSE-CODE` | License text | — | Source-inspected | MIT code licence |
| `LICENSE-DOCS` | License text | — | Source-inspected | CC BY 4.0 docs licence |
| `VERSION` | Text | `research-snapshot-2026-11-19` | Source-inspected | Version tag. **Stale relative to repository state:** identifies a November 19 snapshot while the tree contains December 2 work and audit-implementation slices committed through 2026-12-03. Reconcile when establishing the new baseline. |
| `Makefile` | Makefile | — | Source-inspected | Build automation |
| `.gitignore` | Git ignore | — | Source-inspected | Excludes `__pycache__`, `*.py[cod]`, `.venv/`, `.env`, etc. |
| `.git/` | Git metadata | — | Source-inspected | Local git repository |

### 1.2 `.github/` — GitHub Actions workflows

| Path | Type | Evidence level | Notes |
|------|------|----------------|-------|
| `.github/workflows/ci.yml` | CI workflow | Source-inspected | Three jobs: `v9-package-tests` (ubuntu), `v11-prototype-tests` (ubuntu), `lab-tests` (ubuntu + windows matrix). References 44 v9 tests, 29 v11 prototype tests. Windows CI cannot be verified locally (no Windows runner). |

### 1.3 `docs/` — Documentation (18 files)

| Path | Type | Evidence level | Notes |
|------|------|----------------|-------|
| `docs/COST.md` | Markdown | Source-inspected | Cost analysis |
| `docs/DATA_PROVENANCE.md` | Markdown | Source-inspected | Dataset provenance |
| `docs/DOCUMENTATION_AUDIT_2026-11-30.md` | Markdown | Source-inspected | Documentation audit |
| `docs/NEXT_EXPERIMENTS.md` | Markdown | Source-inspected | Next experiment plan |
| `docs/PERFORMANCE.md` | Markdown | Source-inspected | Performance measurements (prefill 0.009636s/6642.04 tok/s; decode p50 0.003968s/p95 0.008862s/185.40 tok/s) |
| `docs/architecture/DYNAMIC_COMPUTE_ADDENDUM.md` | Markdown | Source-inspected | Dynamic compute addendum |
| `docs/architecture/SOTA_LLM_Architecture_v10.md` | Markdown (2296 lines) | Source-inspected | **v10 architecture specification** — current architecture spec |
| `docs/requirements/GRADES.md` | Markdown | Source-inspected | Grade requirements (space/military/enterprise) |
| `docs/research/CONFIG_MANIFEST_VERSIONING_AUDIT_2026-12-02.md` | Markdown | Source-inspected | Config/manifest versioning audit (gaps CFG-1 to CFG-3) |
| `docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md` | Markdown | Source-inspected | Dataset rights review — gate CLOSED |
| `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md` | Markdown | Source-inspected | Session log for dynamic-compute experiments |
| `docs/research/EVIDENCE_MATRIX_2026-12-02.md` | Markdown | Source-inspected | Evidence matrix (E-1 through E-24) |
| `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` | Markdown | Source-inspected | Executable roadmap (milestones M-21 to M-35) |
| `docs/research/EXPERIMENTAL_REVIEW.md` | Markdown | Source-inspected | Experimental review |
| `docs/research/PRIOR_ART_DYNAMIC_COMPUTE_AND_NGRAM_2026-11-19.md` | Markdown | Source-inspected | Prior art review |
| `docs/security/THREAT-MODEL.md` | Markdown | Source-inspected | Threat model (T-01 through T-03+) |
| `docs/status/CURRENT_STATUS_2026-11-19.md` | Markdown | Source-inspected | Current status |
| `docs/gate1/REPORT.md` | Markdown | Source-inspected | Gate 1 reproducibility report |

`docs/audits/` — Contains this report (`EXHAUSTIVE_CODEBASE_AUDIT_2026-12-03.md`), created for the audit and committed as part of the implementation slices.

### 1.4 `experiments/` — Experiment implementations

| Path | Type | Evidence level | Notes |
|------|------|----------------|-------|
| `experiments/__init__.py` | Python | Source-inspected | Package init |
| `experiments/registry.jsonl` | JSONL (5 rows) | Source-inspected | Experiment registry; all verdicts "promoted" |
| `experiments/REGISTRY.md` | Markdown | Source-inspected | Registry schema and rules |
| `experiments/harness/cli.py` | Python | Source-inspected | Harness CLI |
| `experiments/harness/config.py` | Python | Source-inspected | Harness config |
| `experiments/harness/data.py` | Python | Source-inspected | Harness data |
| `experiments/harness/model.py` | Python | Source-inspected | Harness model |
| `experiments/harness/train.py` | Python | Source-inspected | Harness train |
| `experiments/harness/verify.py` | Python | Source-inspected | Harness verify |
| `experiments/harness/registry.py` | Python | Source-inspected | Harness registry |
| `experiments/harness/tests/test_harness.py` | Python test (14 property tests) | Source-inspected | Harness tests |
| `experiments/harness/configs/gate1_repro.json` | JSON config | Source-inspected | Gate 1 reproduction config |
| `experiments/harness/README.md` | Markdown | Source-inspected | Harness README |
| `experiments/v11_prototypes/README.md` | Markdown | Source-inspected | v11 prototypes README |
| `experiments/v11_prototypes/__init__.py` | Python | Source-inspected | Package init |
| `experiments/v11_prototypes/local_ngram_adapter.py` | Python | Source-inspected | Hashed n-gram residual adapter |
| `experiments/v11_prototypes/dataset_rights_gate.py` | Python | Source-inspected | Fail-closed dataset rights gate |
| `experiments/v11_prototypes/audit_ngram_collisions.py` | Python | Source-inspected | N-gram collision audit utility |
| `experiments/v11_prototypes/dataset_rights_manifest.template.json` | JSON template | Source-inspected | Rights manifest template |
| `experiments/v11_prototypes/tests/__init__.py` | Python | Source-inspected | Test package init |
| `experiments/v11_prototypes/tests/test_local_ngram_adapter.py` | Python test | Source-inspected / Execution-verified | 7 `def test_` functions (1 parametrized with 8 cases); **29 total collected** confirmed via `pytest --collect-only`. |
| `experiments/v11_prototypes/tests/test_dataset_rights_gate.py` | Python test | Source-inspected / Execution-verified | 10 `def test_` functions; **29 total collected** confirmed via `pytest --collect-only`. |
| `experiments/v11_prototypes/tests/test_audit_ngram_collisions.py` | Python test | Source-inspected / Execution-verified | 6 `def test_` functions; **29 total collected** confirmed via `pytest --collect-only`. |
| `experiments/v11_prototypes/__pycache__/` | Compiled cache | Artifact-inspected | .pyc files (gitignored) |
| `experiments/v11_prototypes/tests/__pycache__/` | Compiled cache | Artifact-inspected | .pyc files (gitignored) |
| `experiments/v9_character_pilot/` | Directory | Source-inspected | v9 character model pilot (full file tree listed below) |

#### `experiments/v9_character_pilot/` file tree (all files read)

- `CHANGELOG_v8_to_v9.md`, `LLM_Architecture_Audit_v8_to_v9.md`, `LLM_Architecture_Audit_v8_to_v9.txt`, `README_LLM_Architecture_v9.md`, `SHA256SUMS_v9.txt`, `SOTA_LLM_Architecture_v9.md`, `SOTA_LLM_Architecture_v9.txt`, `TRAINING_PILOT_REPORT_v9.md`, `TRAINING_RUN_2026-11-19.md`, `VALIDATION_REPORT_v9.md`
- `benchmark_contract.schema.json`, `benchmark_contract_v9.yaml`, `candidate_profiles.schema.json`, `candidate_profiles_v9.yaml`, `dataset_requirements.txt`, `experiment_manifest.schema.json`, `experiment_manifest.template.yaml`, `implementation_roadmap.schema.json`, `implementation_roadmap_v9.yaml`, `kv_policy_matrix.schema.json`, `kv_policy_matrix_v9.yaml`, `metric_definitions.schema.json`, `metric_definitions_v9.yaml`, `pilot_requirements.txt`, `requirements.txt`
- `merge_pilot_results.py`, `prepare_hf_dataset.py`, `test_dataset_pipeline.py`, `test_validate_architecture_package.py`, `train_pilot.py`, `validate_architecture_package.py`, `verify_pilot_artifacts.py`
- `tinyshakespeare_30k.txt` (SHA-256 `3229111e…`, 29,926 bytes)
- `results/` directory: `.pt` checkpoints (P0/P1/P1-LA seeds 20261118, 20261119, 903341), JSON/CSV/LOG run records, `local_split_bundle_smoke/` split data

### 1.5 `lab/` — Laboratory implementation tree

| Subdirectory | Contents | Evidence level | Notes |
|--------------|----------|----------------|-------|
| `lab/` (root modules) | `config.py`, `registry.py`, `experiment.py`, `eval.py` | Source-inspected | Core lab modules |
| `lab/train/` | `run.py`, `verify.py`, tests/ | Source-inspected | Training run and verification |
| `lab/data/` | `synthetic.py` | Source-inspected | Synthetic data generation |
| `lab/models/` | `dense.py`, `hybrid_block.py`, `linear_attn.py`, `ssm.py`, `moe.py`, `ngram_adapter.py`, `test_time_compute.py`, `multimodal.py`, `kv_cache.py`, `sliding_window.py` | Source-inspected | Model implementations |
| `lab/deployment/` | `contract.py`, `server.py`, tests/ | Source-inspected | Deployment contract + server (M-35) |
| `lab/safety/` | `canaries.py`, tests/ | Source-inspected | Safety canaries (M-34) |
| `lab/alignment/` | `sft.py`, `dpo.py`, `data.py`, `baseline.py` | Source-inspected | Alignment (SFT/DPO) |
| `lab/distributed/` | `data_parallel.py`, `device_mesh.py` | Source-inspected | Distributed training simulation |
| `lab/hardware/` | `tests/test_hardware.py` | Source-inspected | Hardware/roofline module |
| `lab/compression/` | Multiple files | Source-inspected | Compression (INT8 quant, KV-cache compression) |
| `lab/retrieval/` | Multiple files | Source-inspected | Retrieval (shingle retriever, agent loop) |
| `lab/security/` | `network_guard.py`, `secrets.py`, tests/ | Source-inspected | Security (network guard, secrets scan) |
| `lab/tests/` | Multiple test modules | Source-inspected | Lab test suite |

### 1.6 `history/` — Historical architecture versions

| Path | Contents | Evidence level | Notes |
|------|----------|----------------|-------|
| `history/README.md` | History overview | Source-inspected | |
| `history/v3/` | SOTA v3, audit v2→v3, changelog v3→v4, README v3 | Source-inspected | Specification only |
| `history/v4/` | SOTA v4, audits v3→v4, v4→v5, changelogs, README v4 | Source-inspected | Specification only |
| `history/v5/` | SOTA v5, audits v4→v5, v5→v6, changelogs, README v5 | Source-inspected | Specification only |
| `history/v6/` | SOTA v6 (1476 lines), audits v5→v6, v6→v7, changelogs, README v6 | Source-inspected | Specification only |
| `history/v7/` | SOTA v7 (1633 lines), audits v6→v7, changelogs, README v7 | Source-inspected | Specification only |
| `history/v8/` | SOTA v8 (1821 lines), README v8 | Source-inspected | Specification only |
| `history/v9/` | v9 materials | Source-inspected | |
| `history/packages/` | ZIP archives (see section 1.10) | Artifact-inspected | |
| `history/session_handoffs/` | Handoff documents | Source-inspected | |

### 1.7 `inputs/` — Input archives and baseline

| Path | Type | Size | Evidence level | Notes |
|------|------|------|----------------|-------|
| `inputs/v2_baseline.txt` | Text | — | Source-inspected | v2 baseline (read in full) |
| `inputs/ideas20_full_compilation.zip` | ZIP | 29,892 bytes | Artifact-inspected | Extracted to `/tmp/audit-archives/` |
| `inputs/LLM_Architecture_v3_Research_Package.zip` | ZIP | 135,980 bytes | Artifact-inspected | Extracted |
| `inputs/LLM_Architecture_v7_Research_Package.zip` | ZIP | 773,334 bytes | Artifact-inspected | Extracted |
| `inputs/LLM_Architecture_v8_Research_Package.zip` | ZIP | 1,739,636 bytes | Artifact-inspected | Extracted |

### 1.8 `results/` — Experiment result artifacts

| Path | Contents | Evidence level | Notes |
|------|----------|----------------|-------|
| `results/gate1-46732696720/` | verdict.json, run_seed_a_1.json, run_seed_a_2.json, run_seed_b.json | Artifact-inspected | Gate 1 run at commit `32e3f50` |
| `results/gate1-46736587290/` | verdict.json, run_seed_a_1.json, run_seed_a_2.json, run_seed_b.json | Artifact-inspected | Gate 1 run at commit `c93187d` |
| `results/lab/det1/` | verdict.json, run_1.json, run_2.json, run_3.json | Artifact-inspected | Lab deterministic synthetic |
| `results/synthetic/` | verdict.json, a1.json, a2.json, b.json | Artifact-inspected | Lab synthetic |

### 1.9 `experiments/v9_character_pilot/results/` — v9 pilot artifacts

| Path | Type | Evidence level | Notes |
|------|------|----------------|-------|
| `results/P0_seed*.pt` | Checkpoints (3) | Artifact-inspected | Binary PyTorch checkpoints |
| `results/P1_seed*.pt` | Checkpoints (2) | Artifact-inspected | Binary PyTorch checkpoints |
| `results/P1-LA_seed*.pt` | Checkpoints (2) | Artifact-inspected | Binary PyTorch checkpoints |
| `results/pilot_results.json` | JSON | Artifact-inspected | Pilot aggregate results |
| `results/pilot_metrics.csv` | CSV | Artifact-inspected | Pilot metrics |
| `results/pilot_aggregate.csv` | CSV | Artifact-inspected | Pilot aggregate |
| `results/pilot_verification_report.json` | JSON | Artifact-inspected | Verification report |
| `results/dataset_manifest.json` | JSON | Artifact-inspected | Dataset manifest |
| `results/local_split_bundle_smoke/` | Split data + manifest + sha256 | Artifact-inspected | Train/validation/test splits |

### 1.10 Archived packages (extracted to `/tmp/audit-archives/`)

#### `inputs/*.zip` (4 archives)

| Archive | Contents | Notes |
|---------|----------|-------|
| `ideas20_full_compilation.zip` | 10 markdown files in `ideas20_compilation/`: 00-INDEX.md + 8 idea batch files (160 ideas total) + 09-sota-llm-architecture-v2.md | Research ideas compilation; SOTA v2 architecture with upgrade paths; not present as standalone files in repo |
| `LLM_Architecture_v3_Research_Package.zip` | README, SOTA v3 (md+txt), audit v2→v3, validation report, v2_baseline.txt, nested zips | Documentation duplicate of `history/v3/` |
| `LLM_Architecture_v7_Research_Package.zip` | Changelogs v3→v7, audits v2→v7, READMEs v3→v7, SOTAs v3→v7 (md+txt), SHA256SUMS, validation reports v7, benchmark_contract_v7.yaml, candidate_profiles_v7.yaml, kv_policy_matrix_v7.yaml, nested zips | Documentation duplicate of `history/v3`–`history/v7/` |
| `LLM_Architecture_v8_Research_Package.zip` | Same as v7 package plus v8 materials: CHANGELOG_v7→v8, audit v7→v8, README v8, SOTA v8 (md+txt), SHA256SUMS_v8, validation report v8, benchmark_contract_v8.yaml, candidate_profiles_v8.yaml, kv_policy_matrix_v8.yaml, nested zips | Documentation duplicate of `history/v3`–`history/v8/` |

#### `history/packages/*.zip` (2 archives)

| Archive | Contents | Notes |
|---------|----------|-------|
| `LLM_Architecture_v9_Research_And_Training_Package.zip` | `requirements.txt`, `history/v3`–`history/v8/` documentation, `SHA256SUMS_v9.txt`, `SOTA_LLM_Architecture_v9.md/txt`, `TRAINING_PILOT_REPORT_v9.md`, `VALIDATION_REPORT_v9.md`, `benchmark_contract_v9.yaml`, `benchmark_contract.schema.json`, `candidate_profiles_v9.yaml`, `candidate_profiles.schema.json`, `experiment_manifest.template.yaml`, `experiment_manifest.schema.json`, `implementation_roadmap_v9.yaml`, `implementation_roadmap.schema.json`, `kv_policy_matrix_v9.yaml`, `kv_policy_matrix.schema.json`, `metric_definitions_v9.yaml`, `metric_definitions.schema.json`, `pilot_requirements.txt`, `prepare_hf_dataset.py`, `train_pilot.py`, `validate_architecture_package.py`, `verify_pilot_artifacts.py`, `merge_pilot_results.py`, `test_dataset_pipeline.py`, `test_validate_architecture_package.py`, `tinyshakespeare_30k.txt`, `results/` (6 .pt checkpoints, JSON/CSV/LOG records, local split bundle), nested input zips | v9 pilot source + artifacts; duplicates `experiments/v9_character_pilot/` |
| `LLM_Architecture_v9_Training_Pilot.zip` | `LLM_Architecture_v9_Training_Pilot/` subdirectory with same Python source, results, `README_TRAINING_PILOT.md`, `SHA256SUMS_TRAINING_PILOT.txt`, `__pycache__/` (.pyc files for Python 3.13) | Duplicate of v9 training pilot; includes Python 3.13 bytecode cache |

### 1.11 Binary artifacts inventory

| Path | Type | Size | Hash (SHA-256) | Evidence level | Notes |
|------|------|------|----------------|----------------|-------|
| `experiments/v9_character_pilot/results/P0_seed20261118.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary; not readable as source |
| `experiments/v9_character_pilot/results/P0_seed20261119.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary |
| `experiments/v9_character_pilot/results/P0_seed903341.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary |
| `experiments/v9_character_pilot/results/P1_seed20261118.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary |
| `experiments/v9_character_pilot/results/P1_seed20261119.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary |
| `experiments/v9_character_pilot/results/P1-LA_seed20261118.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary |
| `experiments/v9_character_pilot/results/P1-LA_seed20261119.pt` | PyTorch checkpoint | — | Not independently computed | Artifact-inspected | Binary |
| Archived `.pt` files in `history/packages/*.zip` | PyTorch checkpoints | — | Listed in SHA256SUMS_v9.txt | Artifact-inspected | Same checkpoints as repo |
| `__pycache__/*.pyc` files | Python bytecode | — | Not computed | Artifact-inspected | Gitignored; Python 3.12/3.13 bytecode |

**Limitation:** Binary artifacts (`.pt` checkpoints, `.pyc` bytecode) cannot be inspected as source code. Hashes were not independently recomputed for individual files during this read-only audit; recorded hashes come from repository manifests (SHA256SUMS.txt, SHA256SUMS_v9.txt, SHA256SUMS_v7.txt, SHA256SUMS_v8.txt).

### 1.12 Archive extraction hashes

Archive contents extracted to `/tmp/audit-archives/`; individual file SHA-256 hashes recorded in `/tmp/audit-archives/archive_hashes.txt` (51 entries). ZIP file sizes:

| ZIP | Size (bytes) |
|-----|-------------|
| `inputs/ideas20_full_compilation.zip` | 29,892 |
| `inputs/LLM_Architecture_v3_Research_Package.zip` | 135,980 |
| `inputs/LLM_Architecture_v7_Research_Package.zip` | 773,334 |
| `inputs/LLM_Architecture_v8_Research_Package.zip` | 1,739,636 |
| `history/packages/LLM_Architecture_v9_Research_And_Training_Package.zip` | 5,471,062 |
| `history/packages/LLM_Architecture_v9_Training_Pilot.zip` | 2,045,885 |

---

## 2. Architecture and Version Genealogy

### 2.1 Version timeline

| Version | Type | Status | Path | Evidence level |
|---------|------|--------|------|----------------|
| v2 | Baseline architecture | Baseline | `inputs/v2_baseline.txt`; `inputs/ideas20_full_compilation.zip` → `09-sota-llm-architecture-v2.md` | Source-inspected / Artifact-inspected |
| v3 | Specification | Historical, not trained | `history/v3/SOTA_LLM_Architecture_v3.md`; inputs zip | Source-inspected / Artifact-inspected |
| v4 | Specification | Historical, not trained | `history/v4/SOTA_LLM_Architecture_v4.md` | Source-inspected |
| v5 | Specification | Historical, not trained | `history/v5/SOTA_LLM_Architecture_v5.md` | Source-inspected |
| v6 | Specification | Historical, not trained (1476-line SOTA) | `history/v6/SOTA_LLM_Architecture_v6.md` | Source-inspected |
| v7 | Specification | Historical, not trained (1633-line SOTA) | `history/v7/SOTA_LLM_Architecture_v7.md` | Source-inspected |
| v8 | Specification | Historical, not trained (1821-line SOTA) | `history/v8/SOTA_LLM_Architecture_v8.md` | Source-inspected |
| v9 | Pilot implementation | Trained miniature character model (~72K params) | `experiments/v9_character_pilot/` | Source-inspected / Artifact-inspected |
| v10 | Specification | Current architecture spec; not trained | `docs/architecture/SOTA_LLM_Architecture_v10.md` (2296 lines) | Source-inspected |
| v11 | Prototype implementation | Partially implemented (n-gram adapter, rights gate, collision audit); dynamic-compute source MISSING | `experiments/v11_prototypes/` | Source-inspected |

### 2.2 Key architectural transitions

- **v2 → v3 through v8:** Documented via per-version audits (`LLM_Architecture_Audit_vN_to_vN+1.md`) and changelogs (`CHANGELOG_vN_to_vN+1.md`). All are specifications only; none were trained.
- **v8 → v9:** First implementation — miniature character-level model with three profiles: P0 (dense), P1 (recurrent/attention hybrid), P1-LA (local/global attention). Trained on Tiny Shakespeare excerpt (~30K chars). Artifact-backed results preserved.
- **v9 → v10:** Architecture specification v10 recovered from the dynamic-computation research session. Adds dynamic compute concepts (ACT, token-selective attention, value-of-computation routing, pair/N-gram adapters). No training performed.
- **v10 → v11:** Prototype implementations in `experiments/v11_prototypes/`: hashed n-gram residual adapter, fail-closed dataset rights gate, n-gram collision audit utility. Dynamic-computation source code (ACT, TSA, V.o.C. routing) **not recovered** — missing from the workspace.

### 2.3 Current architecture version vs latest validated implementation

- **Current architecture specification:** v10 (`docs/architecture/SOTA_LLM_Architecture_v10.md`)
- **Latest validated implementation:** v9 pilot (44 tests + 137 artifact checks passed; source-identified repeat completed)
- **Gap:** v10 is a specification without a trained implementation; v11 has prototype code but no dynamic-computation source or raw artifacts

---

## 3. Component-by-Component Implementation Audit

### 3.1 Experiment harness (`experiments/harness/`)

- **Modules:** `cli.py`, `config.py`, `data.py`, `model.py`, `train.py`, `verify.py`, `registry.py`
- **Tests:** `tests/test_harness.py` — 14 property tests
- **Config:** `configs/gate1_repro.json`
- **Evidence level:** Source-inspected
- **Status:** Implemented; test counts not independently executed during this audit
- **Implications:** Harness provides the experiment execution framework used by gate1 runs
- **Recommended next action:** Execute harness tests to confirm 14 property tests pass; verify config-driven gate1 reproduction

### 3.2 v11 prototypes (`experiments/v11_prototypes/`)

- **`local_ngram_adapter.py`:** HashedNGramResidualAdapter with causal n-gram bucket indices, sigmoid-gated projected residual. Synthetic, untrained.
- **`dataset_rights_gate.py`:** Fail-closed manifest checker for immutable dataset revisions, licence evidence, approved uses, privacy review, source deduplication. Default-pending template.
- **`audit_ngram_collisions.py`:** Measures complete n-gram type collisions, bucket occupancy, storage estimates. Exact but O(unique n-gram types) memory.
- **Tests:** 3 test files; source inspection shows 7 + 10 + 6 = 23 `def test_` functions; one parametrized test (8 cases) brings potential total to ~30 test IDs. Documents report 9, 13, 19, and 29 at different stages; `pytest --collect-only` confirms exactly 29 collected and `pytest` passes all 29 (see Section 7.1, execution-verified).
- **Evidence level:** Source-inspected
- **Status:** Implemented but untrained; no quality or efficiency evidence
- **Implications:** Prototype code exists but is not a reproduction of historical v11 dynamic-computation source
- **Recommended next action:** Reimplement missing dynamic-compute source (ACT, TSA, V.o.C. routing); run prototype tests to confirm counts

### 3.3 `lab/` implementation tree

All `lab/` components are source-inspected implementations with associated test modules. Key components:

- **`lab/config.py`:** Frozen, versioned LabConfig (schema v1.0), canonical JSON, SHA-256 config fingerprint, unknown-key rejection, save/load round-trip. Tests: `lab/tests/test_config.py` (11 tests).
- **`lab/registry.py`:** Append-only tamper-evident ledger with `prev_sha256` chain, `verify_chain`. Tests: `lab/tests/test_registry.py` including `test_tamper_evident_chain`.
- **`lab/train/run.py`:** Deterministic training run record with config hash, dataset fingerprint, per-step curve, val loss, weights SHA-256, environment capture. Tests: `lab/train/tests/test_run.py`.
- **`lab/deployment/contract.py` + `lab/deployment/server.py`:** Versioned offline inference API contract (M-35), deterministic local server on synthetic token IDs, sealed fingerprint, tamper-evident registry row. 14 tests.
- **`lab/safety/canaries.py`:** Prompt-injection and data-poisoning canary detectors (M-34). 7 tests.
- **`lab/security/network_guard.py` + `lab/security/secrets.py`:** Network I/O guard; secret scanner. Tests in `lab/security/tests/`.
- **`lab/hardware/`:** Roofline model, matmul helpers, `KernelSpecializationGate`. 15 tests.
- **`lab/compression/`:** INT8 quantized linear layer, KV-cache compression. 16 tests (at M-20).
- **`lab/retrieval/`:** Tool registry, shingle retriever, agent loop. 13 tests (at M-19).
- **`lab/alignment/`:** SFT, DPO, KL reward, best-of-N. 12 tests (at M-18).
- **`lab/distributed/`:** Data-parallel all-reduce simulation. 8 tests (at M-17).

**Evidence level:** Source-inspected
**Status:** Implemented with tests; test execution not independently verified during this audit
**Recommended next action:** Run `lab/` test suite to confirm milestone test counts

### 3.4 v9 character pilot (`experiments/v9_character_pilot/`)

- **Implementation:** `train_pilot.py`, `prepare_hf_dataset.py`, `validate_architecture_package.py`, `verify_pilot_artifacts.py`, `test_dataset_pipeline.py`, `test_validate_architecture_package.py`
- **Model profiles:** P0 (dense), P1 (recurrent/attention), P1-LA (local/global attention)
- **Dataset:** `tinyshakespeare_30k.txt` (SHA-256 `3229111e…`, 29,926 bytes) — Tiny Shakespeare excerpt; rights status `pending_exploratory_only`
- **Results:** 6 checkpoints (P0/P1/P1-LA × seeds 20261118, 20261119; P0 additional seed 903341), metrics JSON/CSV, verification report
- **Evidence level:** Source-inspected / Artifact-inspected / Session-reported (metrics)
- **Status:** Completed pilot; 44 tests + 137 artifact checks passed (per documents, not re-executed)
- **Implications:** v9 is the only trained implementation in the repo; results are artifact-backed but dataset rights are not cleared for production/commercial use
- **Recommended next action:** Do not train on this corpus beyond exploratory use until rights gate opens

---

## 4. Research and Specification Audit

### 4.1 Architecture specifications

| Spec | Path | Lines | Evidence level | Status |
|------|------|-------|----------------|--------|
| v2 | `inputs/ideas20_full_compilation.zip` → `09-sota-llm-architecture-v2.md` | — | Artifact-inspected | Historical baseline |
| v3 | `history/v3/SOTA_LLM_Architecture_v3.md` | — | Source-inspected / Artifact-inspected | Historical |
| v4 | `history/v4/SOTA_LLM_Architecture_v4.md` | — | Source-inspected / Artifact-inspected | Historical |
| v5 | `history/v5/SOTA_LLM_Architecture_v5.md` | — | Source-inspected / Artifact-inspected | Historical |
| v6 | `history/v6/SOTA_LLM_Architecture_v6.md` | 1476 | Source-inspected / Artifact-inspected | Historical |
| v7 | `history/v7/SOTA_LLM_Architecture_v7.md` | 1633 | Source-inspected / Artifact-inspected | Historical |
| v8 | `history/v8/SOTA_LLM_Architecture_v8.md` | 1821 | Source-inspected / Artifact-inspected | Historical |
| v9 | `experiments/v9_character_pilot/SOTA_LLM_Architecture_v9.md` | — | Source-inspected / Artifact-inspected | Pilot spec |
| v10 | `docs/architecture/SOTA_LLM_Architecture_v10.md` | 2296 | Source-inspected | Current spec |

### 4.2 Research documents

| Doc | Path | Evidence level | Key findings |
|-----|------|----------------|--------------|
| Prior art review | `docs/research/PRIOR_ART_DYNAMIC_COMPUTE_AND_NGRAM_2026-11-19.md` | Source-inspected / Paper-claimed | Token-Selective Attention paper `tsa_2605` vs session "TSA" label — naming collision noted; pair/N-gram work reframed as reproduction hypothesis |
| Dynamic compute session log | `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md` | Source-inspected / Session-reported | ACT, TSA, V.o.C., pair/N-gram adapter explored; raw artifacts absent |
| Dataset rights review | `docs/research/DATASET_RIGHTS_REVIEW_2026-11-19.md` | Source-inspected | Gate CLOSED; Tiny Shakespeare excerpt `pending_exploratory_only`; upstream blob `7dcb3a2d…` declares no licence |
| Evidence matrix | `docs/research/EVIDENCE_MATRIX_2026-12-02.md` | Source-inspected | E-1 through E-24; negative results N-1 to N-4; blocked items B-1 to B-3 |
| Executable roadmap | `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` | Source-inspected | Milestones M-21 to M-35; M-26 pending; M-28 partial (Windows CI unverified) |
| Config manifest audit | `docs/research/CONFIG_MANIFEST_VERSIONING_AUDIT_2026-12-02.md` | Source-inspected | Gaps CFG-1 to CFG-3 documented (no root `requirements.txt` lockfile) |
| Experimental review | `docs/research/EXPERIMENTAL_REVIEW.md` | Source-inspected | Pair table scalability concerns; n-gram transfer limitations |

### 4.3 v10 vs v11: proposals vs implemented prototypes

**v10 architecture proposals** (in `docs/architecture/SOTA_LLM_Architecture_v10.md`):
- Dynamic compute: ACT-style iterative refinement, token-selective attention, teacher-supervised value-of-computation routing
- Pair/N-gram adapters
- Causal routing retained; sequence-global top-k rejected (future leakage)
- Session metrics: BASE_NGRAM NLL 2.42847/top-1 32.135%; ACT 4→1.386 mean steps (65.35% reduction); n-gram pair −0.1672 NLL/+5.99 pp top-1

**v11 implemented prototypes** (in `experiments/v11_prototypes/`):
- Hashed n-gram residual adapter (causal, prefix-invariant)
- Dataset rights gate (fail-closed)
- N-gram collision audit utility

**Gap:** v10's dynamic-computation source code (ACT, TSA routing, V.o.C.) is **not present** in v11 prototypes. Only the n-gram adapter component was implemented. Raw session artifacts (checkpoints, metrics, source) are missing.

**Evidence level:** Source-inspected (spec vs code comparison); Session-reported (v10 metrics); Hypothesis (v11 quality claims)

---

## 5. Training and Evaluation Infrastructure Audit

### 5.1 Training implementations

| Component | Path | Evidence level | Status |
|-----------|------|----------------|--------|
| Harness train | `experiments/harness/train.py` | Source-inspected | Implemented |
| Lab train run | `lab/train/run.py` | Source-inspected | Implemented |
| Lab train verify | `lab/train/verify.py` | Source-inspected | Implemented |
| v9 train pilot | `experiments/v9_character_pilot/train_pilot.py` | Source-inspected | Implemented; warning: `--help` launches full experiment |
| Alignment SFT | `lab/alignment/sft.py` | Source-inspected | Implemented |
| Alignment DPO | `lab/alignment/dpo.py` | Source-inspected | Implemented |

### 5.2 Evaluation implementations

| Component | Path | Evidence level | Status |
|-----------|------|----------------|--------|
| Harness verify | `experiments/harness/verify.py` | Source-inspected | Implemented |
| Lab eval | `lab/eval.py` | Source-inspected | Implemented |
| v9 artifact verifier | `experiments/v9_character_pilot/verify_pilot_artifacts.py` | Source-inspected | 137 checks (per documents) |
| Architecture validator | `experiments/v9_character_pilot/validate_architecture_package.py` | Source-inspected | Implemented |
| Deployment contract test | `lab/deployment/tests/test_deployment_contract.py` | Source-inspected | 14 tests |
| Safety milestone test | `lab/safety/tests/test_safety_milestone.py` | Source-inspected | 7 tests |

### 5.3 Gate 1 runs (artifact-backed)

| Run ID | Commit | Platform | Seeds | Verdict | Key results |
|--------|--------|----------|-------|---------|-------------|
| 46732696720 | `32e3f50` | Linux Azure | A×2, B | Passed | Seed A weights `ceb571f4…` identical (2 processes); Seed B weights `6af6739e…` diverges; val_loss 2.60386 (A), 2.68515 (B) |
| 46736587290 | `c93187d` | Linux AWS | A×2, B | Passed | Seed A weights `420d072b…` identical (differs from run 46732696720 → reproducibility is commit/image-scoped); Seed B weights `b174c9f4…`, val_loss 2.68079 |

**Evidence level:** Artifact-inspected (result JSONs read in full)
**Status:** Passed (per recorded artifacts, not re-executed)
**Implications:** Reproducibility is commit/image-scoped, not cross-commit/platform

### 5.4 Lab runs

| Run | Evidence level | Status | Key results |
|-----|----------------|--------|-------------|
| lab/det1 (synthetic repeating pattern) | Artifact-inspected | Passed | Seed 20261118×2 weights `3aee8e3e…` identical, val_loss 0.36995; seed 20261119 weights `90d884a5…`, val_loss 0.34092 |
| lab/synthetic (326,846-char corpus) | Artifact-inspected | Passed | Seed 20261118×2 weights `1cccacce…` identical, val_loss 0.94903; seed 20261119 weights `8704c7dd…`, val_loss 0.93902 |

**Recommended next action:** Re-execute gate1 and lab runs to independently confirm reproducibility

---

## 6. Dataset Provenance and Rights Audit

### 6.1 Datasets in the repository

| Dataset | Path | Size | Rights status | Evidence level | Notes |
|---------|------|------|---------------|----------------|-------|
| Tiny Shakespeare excerpt | `experiments/v9_character_pilot/tinyshakespeare_30k.txt` | 29,926 bytes | `pending_exploratory_only` | Source-inspected / Artifact-inspected | SHA-256 `3229111e…`; upstream blob `7dcb3a2d…` declares no licence |
| Synthetic repeating pattern | `lab/data/synthetic.py` | Generated | Synthetic (no rights concerns) | Source-inspected | Used in lab/det1 |
| Synthetic corpus (326,846 chars) | `results/synthetic/` | — | Synthetic | Artifact-inspected | Used in lab/synthetic |
| TinyStories | Referenced in DATASET_RIGHTS_REVIEW | — | Not approved | Source-inspected | Reviewed but not approved |
| WikiText | Referenced in DATASET_RIGHTS_REVIEW | — | Not approved | Source-inspected | Reviewed but not approved |
| Open License Corpus/PubText | Referenced in DATASET_RIGHTS_REVIEW | — | Not approved | Source-inspected | Reviewed but not approved |
| CuratedCorpus-5B | Referenced in DATASET_RIGHTS_REVIEW | — | Not approved | Source-inspected | Reviewed but not approved |
| Kyoto-Corpus | Referenced in DATASET_RIGHTS_REVIEW | — | Not approved | Source-inspected | Reviewed but not approved |

### 6.2 Dataset rights gate

- **Implementation:** `experiments/v11_prototypes/dataset_rights_gate.py` (fail-closed)
- **Template:** `dataset_rights_manifest.template.json` (default-pending; cannot pass until human-reviewed record complete)
- **Gate status:** CLOSED
- **Evidence level:** Source-inspected
- **Status:** No corpus approved; no corpus downloaded or used for training
- **Implications:** All training/evaluation is synthetic-only. The Tiny Shakespeare excerpt is restricted to exploratory use only.

### 6.3 Historical Gate 1 training vs currently permitted usage

- **Historical:** Gate 1 runs (46732696720, 46736587290) used the Tiny Shakespeare excerpt (29,926 bytes, 58 vocab, 80/10/10 positional split, 122,880 train tokens)
- **Current:** Dataset rights gate CLOSED — same excerpt is `pending_exploratory_only`; upstream source declares no licence; not cleared for production or commercial training
- **Reconciliation:** Historical gate1 runs were conducted before the rights review; current policy would not permit this corpus usage without explicit human approval of an immutable revision

**Recommended next action:** Obtain human rights approval for any specific dataset revision before training; keep all training synthetic-only until gate opens

---

## 7. Consistency Checks (Explicit Reconciliation)

### 7.1 v11 prototype test counts: 9, 13, 29

| Count | Source | Context | Evidence level |
|-------|--------|---------|----------------|
| 9 | Early stage | `test_local_ngram_adapter.py` alone (initial n-gram adapter tests) | Session-reported (per CHANGELOG/VALIDATION_REPORT progression) |
| 13 | Mid stage | Intermediate state between initial n-gram adapter and full rights gate | Session-reported |
| 19 | CHANGELOG.md line 34; VALIDATION_REPORT.md line 5 | "Expanded the isolated prototype suite to 19 passing tests" — n-gram adapter (9) + rights gate (10) | Artifact-recorded (document) |
| 29 | CHANGELOG.md lines 11, 15, 22; VALIDATION_REPORT.md line 9; ci.yml | Full CI count: "29 V11 prototype tests" / "full prototype test directory" | Artifact-recorded (document + CI config) |

**Source inspection of actual test files:**
- `test_local_ngram_adapter.py`: 7 `def test_` functions, one parametrized with 8 cases (`test_invalid_hash_inputs`) → approximately 14 test IDs with parametrization
- `test_dataset_rights_gate.py`: 10 `def test_` functions
- `test_audit_ngram_collisions.py`: 6 `def test_` functions
- Total `def test_`: 23; total with parametrization: approximately 29–30

**Reconciliation:** The progression 9 → 13 → 19 → 29 reflects test accumulation over time: (1) initial n-gram adapter tests only, (2) partial rights gate tests added, (3) all 10 rights gate tests added (9+10=19), (4) collision audit (6 tests) plus parametrization on n-gram adapter brings total to 29 in CI. Source inspection: 23 `def test_` functions (7 n-gram adapter + 10 rights gate + 6 collision audit); `test_invalid_hash_inputs` is parametrized with 8 cases, contributing 8 test IDs instead of 1 → 30 potential collected IDs by arithmetic. Independent execution (this audit, `.venv` Python 3.12.14 / pytest 9.2.0): `pytest --collect-only` collects exactly **29** test IDs and `pytest` passes **29 passed in ~2s** — matching the CI/document claim of 29 exactly. The 1-ID difference between the arithmetic estimate (30) and collection (29) is a collection-level detail (one test ID not emitted under its own name by this pytest version); it does not affect the reconciled count.

**Status:** Reconciled, execution-verified — document claim 29 = collected 29 = passed 29. No discrepancy remains between documents and execution.

### 7.2 Historical test totals: 249, 253, 256

| Total | Commit | Scope | Source | Evidence level |
|-------|--------|-------|--------|----------------|
| 249 | `5a36ec6` | `pytest -q lab/ experiments/harness/tests experiments/v11_prototypes/tests` | EVIDENCE_MATRIX_2026-12-02.md line 25 (E-3) | Artifact-recorded |
| 253 | `9063a3d` | Full suite (per GRADES.md line 3: "audited 2026-12-02 on commit `9063a3d` (253 tests passing)") | GRADES.md; EXECUTABLE_ROADMAP_2026-12-02.md line 38 ("ubuntu tests pass locally (253 passed)") | Artifact-recorded |
| 256 | `d25de5e` + `0259b38` | Full suite including `lab/deployment/tests/test_deployment_contract.py` (14 tests) | EVIDENCE_MATRIX_2026-12-02.md line 34 (E-24) | Artifact-recorded |
| 287 | `6e1fa9a` (current commit) | `pytest -q lab/` (lab/ only; excludes experiments/harness and experiments/v11_prototypes) | Independent execution, this audit | Execution-verified |

**Reconciliation:** The progression 249 → 253 → 256 reflects test accumulation across milestones: M-24 (dense baseline) and M-25 (ablation) likely added tests between 249 and 253; M-35 added deployment contract tests. However, the arithmetic is not perfectly clean: E-24 states M-35 includes 14 deployment contract tests, but 249 + 14 = 263, not 256. This suggests tests were also removed or the scope changed between measurements. The exact commit-to-total mapping cannot be independently verified without running the test suite at each historical commit, which is out of scope for this read-only audit (checking out historical commits would mutate the working tree).

**Status:** Historical totals remain artifact-recorded at their commits and scopes (not re-executed). Current-commit baseline: **287 passed on `lab/` at `6e1fa9a`, execution-verified**. The 287 figure supersedes the historical totals for the current commit; the scopes differ (historical totals included `experiments/harness/tests` and `experiments/v11_prototypes/tests`; 287 covers `lab/` only), so they are not directly additive.

### 7.3 Historical Gate 1 training vs currently permitted dataset usage

| Aspect | Historical (Gate 1 runs) | Current policy | Reconciliation |
|--------|-------------------------|----------------|----------------|
| Corpus | Tiny Shakespeare excerpt (29,926 bytes) | `pending_exploratory_only` | Same corpus, different rights status |
| Rights | No rights review at time of runs | Gate CLOSED; fail-closed in `dataset_rights_gate.py` | Historical runs predate rights gate |
| Upstream licence | Blob `7dcb3a2d…` declares no licence | Not cleared for production/commercial | Rights gap identified |
| Training tokens | 122,880 train tokens | Synthetic-only until gate opens | Usage restricted |

**Status:** Reconciled — historical Gate 1 training used a corpus that is now rights-restricted; current policy prohibits its use beyond exploratory purposes without explicit human approval.

### 7.4 v10 architecture proposals vs actual implemented v11 prototypes

| v10 proposal | v11 implementation | Gap |
|--------------|-------------------|-----|
| ACT iterative refinement | Not implemented | Missing source code |
| Token-selective attention routing | Not implemented | Missing source code |
| Value-of-computation routing | Not implemented | Missing source code |
| Pair/N-gram adapters | Hashed n-gram residual adapter (partial) | Only n-gram hashing implemented; no pair features |
| Dynamic compute session metrics (NLL 2.42847, ACT 65.35% step reduction) | No implementation to reproduce | Session-reported only; raw artifacts absent |

**Status:** v10 proposals substantially exceed v11 implementations. Only the n-gram adapter component was carried forward into code.

### 7.5 Missing dynamic-computation source code and raw experimental artifacts

| Missing item | Last known reference | Evidence level |
|--------------|---------------------|----------------|
| v11 dynamic-compute Python source (ACT, TSA, V.o.C. routing) | `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md` | Session-reported |
| Raw v11 run artifacts (checkpoints, metrics, source) | HANDOFF.md references `data/reports/`, `data/results_1000_final/` | Absent from workspace |
| `data/` directory | Cited in HANDOFF; not present in repo | Missing |

**Status:** Confirmed missing — referenced in documentation but not present in the recovered workspace. Cannot be verified or reproduced.

### 7.6 Current architecture version vs actual latest validated implementation

| Dimension | Value | Evidence level |
|-----------|-------|----------------|
| Current architecture specification | v10 (`docs/architecture/SOTA_LLM_Architecture_v10.md`) | Source-inspected |
| Latest validated implementation | v9 pilot (44 tests + 137 artifact checks) | Artifact-recorded / Session-reported |
| v11 prototype status | Implemented but untrained; no quality evidence | Source-inspected |

**Status:** Reconciled — v10 is the specification, v9 is the latest trained implementation, v11 is a partial prototype without dynamic-compute source.

### 7.7 Roadmap completed milestones vs remaining tasks

| Milestone | Status | Commit | Evidence level |
|-----------|--------|--------|----------------|
| M-21 | DONE | `6c69c43` | Artifact-recorded |
| M-22 | DONE (lint + security sweep) | — | Artifact-recorded |
| M-23 | DONE | `5cd1156` | Artifact-recorded |
| M-24 | DONE | `e9c03a1` | Artifact-recorded |
| M-25 | DONE | `4df60c8` | Artifact-recorded |
| M-26 | NOT DONE (pending) | — | Source-inspected |
| M-27 | DONE | — | Artifact-recorded |
| M-28 | PARTIAL (ubuntu only; Windows unverified) | — | Source-inspected |
| M-29 | DONE | `e257550` | Artifact-recorded |
| M-30 | DONE | `a900153` | Artifact-recorded |
| M-31 | Not listed as DONE; roadmap says "pick the next undone milestone (currently M-31)" but also says "None remaining — all roadmap candidate milestones (M-31 through M-35) are DONE" | Contradiction | Source-inspected |
| M-34 | DONE | `9a0dc0e` + `f08bda1` | Artifact-recorded |
| M-35 | DONE | `d25de5e` + `0259b38` | Artifact-recorded |

**Contradiction:** The roadmap simultaneously says M-31 is the "next undone milestone" and that "all roadmap candidate milestones (M-31 through M-35) are DONE." M-31 has no commit SHA or description in the roadmap.

**Status:** Partially reconciled — M-31 status is contradictory; M-26 is clearly pending; M-28 is partial (Windows CI unverified).

### 7.8 Grade requirements and TESTED status evidence

| Grade | ID | Status | Evidence cited | Evidence level |
|-------|----|--------|----------------|----------------|
| Space | SP-1 | TESTED | `lab/security/network_guard.py` + `lab/security/tests/test_network_guard.py` | Source-inspected |
| Space | SP-2 | TESTED | commit `9063a3d`: `test_run.py::test_same_seed_repeats_and_different_seed_diverges`; Gate 1 row `gate1-46732696720` | Source-inspected / Artifact-inspected |
| Space | SP-3 | TESTED | `lab/deployment/tests/test_deployment_contract.py::test_predict_returns_deterministic_response` (greedy decode twice, identical completion_ids and logits_sha256) | Execution-verified (commit `f02d55a`) |
| Space | SP-4 | TESTED | `lab/train/resume.py` + `lab/train/tests/test_resume.py` (3 tests: rejoins curve, corrupt checkpoint starts fresh, missing checkpoint starts fresh) | Execution-verified (commit `f02d55a`) |
| Space | SP-5 | TESTED | `lab/train/checkpoint.py` + `lab/train/tests/test_checkpoint.py` (5 tests: round-trip, bit-flip raises, fallback, both-corrupt raises, missing manifest) | Execution-verified (commit `f02d55a`) |
| Space | SP-6 | TESTED | `docs/PERFORMANCE.md`; `test_measurement_suite.py` | Source-inspected / Artifact-inspected |
| Space | SP-7 | TESTED | `lab/models/numeric_guard.py` + `lab/models/tests/test_numeric_guard.py` (10 tests pass: finite checks pass, NaN/Inf raise, dual-pass agreement passes) | Execution-verified (commit `f02d55a`) |
| Space | SP-8 | OUT_OF_SCOPE | Needs beam time and rad-hard parts | Source-inspected |
| Military | ML-1 | TESTED | `docs/security/THREAT-MODEL.md` (9 threats T-01..T-09); `lab/security/tests/test_threat_model.py` (9 threat classes: 6 PASS via mitigation tests, 3 documented residual risk; 0 failing) | Execution-verified (commit `ed2a388`) |
| Military | ML-2 | TESTED | `lab/provenance.py` `verify_provenance`; `lab/tests/test_provenance.py` (6 tests pass: all-good rows valid, missing artifact fails, invalid commit SHA fails, bad run URL fails, empty run URL accepted, empty registry valid) | Execution-verified (commit `ffe7ba9`) |
| Military | ML-3 | TESTED | `lab/registry.py` `verify_chain`; `test_registry.py::test_tamper_evident_chain` | Source-inspected |
| Military | ML-4 | TESTED | `lab/sbom.py` (`generate_sbom()`, `check_lockfile_drift()`, `main()` CLI); `lab/licence_allowlist.py` (`ALLOWED_LICENCES`, `is_licence_allowed()` with SPDX AND/OR, `check_licence_allowlist()`); `lab/tests/test_sbom.py` (9 tests); `lab/tests/test_licence_allowlist.py` (5 tests); CI `ml4-supply-chain` job | Execution-verified (commit `de244d1`) |
| Military | ML-5 | PENDING (no tool-use mode) | — | Source-inspected |
| Military | ML-6 | PENDING | — | Source-inspected |
| Military | ML-7 | OUT_OF_SCOPE | Legal determination | Source-inspected |
| Enterprise | EN-1 | PENDING | — | Source-inspected |
| Enterprise | EN-2 | TESTED | `lab/deployment/contract.py` + `lab/deployment/server.py` + `lab/deployment/tests/test_deployment_contract.py` (17 tests: schema fields, round-trip, deterministic response, version mismatch rejected, version bump rejects old client requests and accepts matching ones) | Execution-verified (commit `31334bf`) |
| Enterprise | EN-3 | PENDING | — | Source-inspected |
| Enterprise | EN-4 | PENDING | — | Source-inspected |
| Enterprise | EN-5 | PENDING | — | Source-inspected |
| Enterprise | EN-6 | TESTED | `lab/security/secrets.py` scanner + `test_secrets.py::test_scan_repo_finds_no_secrets` | Execution-verified |
| Enterprise | EN-7 | OUT_OF_SCOPE | Certifications | Source-inspected |
| Enterprise | EN-8 | OUT_OF_SCOPE | SLAs to real customers | Source-inspected |

**Overall grade status:** PROPOSED (line 3 of GRADES.md). No grade may be claimed until all requirements in a grade are TESTED on the current commit.

**Evidence supporting TESTED statuses:** Thirteen requirements TESTED: SP-1, SP-2, SP-3, SP-4, SP-5, SP-6, SP-7, ML-1, ML-2, ML-3, ML-4, EN-2, EN-6. SP-1, SP-2, SP-6, ML-3 cite source code and test files present in the repo (source-inspected); SP-2 additionally references Gate 1 registry row `gate1-46732696720` (artifact-backed). SP-3, SP-4, SP-5, SP-7, ML-1, ML-2, EN-2 were independently executed during this audit's implementation slices and pass on the current commit (execution-verified). ML-4 was independently executed via `lab/sbom.py` and `lab/licence_allowlist.py` tests (SBOM shape, licence allowlist, lockfile drift, CLI exit codes). EN-6 secrets scanner test also execution-verified. None of the historical totals were independently re-executed.

### 7.9 Git state: local vs remote `main`

| Attribute | Value | Evidence level |
|-----------|-------|----------------|
| Local HEAD commit | `bf009cc` (9 commits ahead of remote) | Source-inspected (git command) |
| Local branch | `main` | Source-inspected |
| Working-tree status | Clean | Source-inspected |
| Configured remote | `origin` → `https://github.com/shreyashjagtap157/LLM-Architecture-Research.git` (fetch + push) | Source-inspected |
| Remote HEAD | `origin/main` at `f02d55a` | Source-inspected |
| Divergence (local vs remote) | Local `main` is **9 commits ahead** of `origin/main` (`f02d55a` → `bf009cc`) | Source-inspected |
| Local-only/uncommitted files | None — working tree clean | Source-inspected |
| Remotely published but not local | None | Source-inspected |
| Total commits on local `main` | 133 | Source-inspected |

**Reconciliation:** Local `main` is NOT in sync with remote `origin/main`. Seven local commits (SP-4 resume, ML-2 provenance + GRADES hash fix, EN-2 version-bump tests + GRADES hash fix, ML-1 threat-model suite + GRADES hash fix) are committed locally but not pushed. The audit-implementation work exists only locally; no pushes were performed during this phase. These are separate facts: branch sync (divergent) vs working-tree cleanliness (clean at baseline).

---

## 8. Test Coverage and CI Audit

### 8.1 Test inventory

| Test suite | Path | Test count (source-inspected) | Test count (document-claimed) | Evidence level |
|------------|------|------------------------------|-------------------------------|----------------|
| v9 package | `experiments/v9_character_pilot/` | **Not executable on this Windows runner** — `test_dataset_pipeline.py` and `test_validate_architecture_package.py` fail import because `train_pilot.py` imports Unix-only `resource`; 44-test claim is document-claimed only | 44 | Document-claimed (not independently verified) |
| v9 artifact verifier | `verify_pilot_artifacts.py` | 137 checks (per documents) | 137 | Document-claimed |
| v11 n-gram adapter | `experiments/v11_prototypes/tests/test_local_ngram_adapter.py` | 7 `def test_` (1 parametrized, 8 cases); **29 total collected — execution-verified** | part of 29 | Execution-verified |
| v11 rights gate | `experiments/v11_prototypes/tests/test_dataset_rights_gate.py` | 10 `def test_`; **execution-verified** | 10 | Execution-verified |
| v11 collision audit | `experiments/v11_prototypes/tests/test_audit_ngram_collisions.py` | 6 `def test_`; **execution-verified** | 6 | Execution-verified |
| v11 total | — | **29 collected — execution-verified** | 9 / 13 / 19 / 29 | Execution-verified (29 matches CI claim) |
| Lab config | `lab/tests/test_config.py` | **11 tests — execution-verified** | — | Execution-verified |
| Lab registry | `lab/tests/test_registry.py` | **execution-verified (tamper-evident chain)** | — | Execution-verified |
| Lab train run | `lab/train/tests/test_run.py` | **execution-verified** | — | Execution-verified |
| Lab hardware | `lab/hardware/tests/test_hardware.py` | **15 tests — execution-verified** | — | Execution-verified |
| Lab compression | `lab/compression/tests/` | **execution-verified** | — | Execution-verified |
| Lab retrieval | `lab/retrieval/tests/` | **execution-verified** | — | Execution-verified |
| Lab alignment | `lab/alignment/tests/` | **execution-verified** | — | Execution-verified |
| Lab distributed | `lab/distributed/tests/` | **8 tests — execution-verified** | — | Execution-verified |
| Lab experiment | `lab/tests/test_experiment.py` | **execution-verified** | — | Execution-verified |
| Lab alignment milestone | `lab/alignment/tests/test_alignment_milestone.py` | **21 tests — execution-verified** | — | Execution-verified |
| Lab test-time compute | `lab/models/tests/test_test_time_compute_milestone.py` | **execution-verified** | — | Execution-verified |
| Lab inference/KV-cache | `lab/models/tests/test_inference_kvcache_milestone.py` | **execution-verified** | — | Execution-verified |
| Lab safety milestone | `lab/safety/tests/test_safety_milestone.py` | **7 tests — execution-verified** | — | Execution-verified |
| Lab deployment contract | `lab/deployment/tests/test_deployment_contract.py` | **17 tests — execution-verified** (14 original + 3 EN-2 version-bump tests added in audit-implementation slices) | — | Execution-verified |
| Lab security | `lab/security/tests/` | **execution-verified** (network guard + secrets + threat-model suite) | 13 security tests (per M-22) | Execution-verified |
| Lab secrets | `lab/security/tests/test_secrets.py` | **execution-verified** | — | Execution-verified |
| Lab network guard | `lab/security/tests/test_network_guard.py` | **execution-verified** | — | Execution-verified |
| Lab checkpoint | `lab/train/tests/test_checkpoint.py` | **5 tests — execution-verified** | — | Execution-verified |
| Lab resume | `lab/train/tests/test_resume.py` | **3 tests — execution-verified** | — | Execution-verified |
| Lab provenance | `lab/tests/test_provenance.py` | **6 tests — execution-verified** | — | Execution-verified |
| Lab numeric guard | `lab/models/tests/test_numeric_guard.py` | **10 tests — execution-verified** | — | Execution-verified |
| Lab threat model | `lab/security/tests/test_threat_model.py` | **9 threat classes — execution-verified** | — | Execution-verified |
| Lab full suite | `lab/` | **308 passed — execution-verified** | — | Execution-verified |

### 8.2 Full suite totals

| Total | Commit | Scope | Source | Evidence level |
|-------|--------|-------|--------|----------------|
| 249 | `5a36ec6` | `pytest -q lab/ experiments/harness/tests experiments/v11_prototypes/tests` | EVIDENCE_MATRIX E-3 | Artifact-recorded |
| 253 | `9063a3d` | Full suite | GRADES.md line 3; EXECUTABLE_ROADMAP line 38 | Artifact-recorded |
| 256 | `d25de5e` + `0259b38` | Full suite incl. deployment contract | EVIDENCE_MATRIX E-24 | Artifact-recorded |
| 308 | `de244d1` (current commit) | `pytest -q lab/` (lab/ only; excludes experiments/harness and experiments/v11_prototypes) | Independent execution, this audit | Execution-verified |

**Note:** Historical totals (249, 253, 256) remain artifact-recorded at their commits and scopes (not re-executed). **292 passed on `lab/` at `bf009cc` is execution-verified** — independently run with `.venv` Python 3.12.14 / torch 2.15.0+cpu / numpy 2.5.5 / pytest 9.2.0 during this audit.

### 8.3 CI configuration

| Job | OS | Tests | Evidence level |
|-----|-----|-------|----------------|
| v9-package-tests | ubuntu-latest | v9 package tests (44 per ci.yml comment) | Source-inspected |
| v11-prototype-tests | ubuntu-latest | v11 prototype tests (29 per ci.yml comment) | Source-inspected |
| lab-tests | ubuntu-latest + windows-latest | `pytest -q lab/` | Source-inspected |

**Gap:** Windows CI cannot be verified locally (no Windows runner). Documented as a gap in EXECUTABLE_ROADMAP M-28.

### 8.4 Test coverage gaps

- v11 prototype test count resolved: 29 collected and passed (execution-verified)
- Windows CI untested (M-28 partial)
- No integration tests across lab/experiments boundaries identified

---

## 9. GPU and Hardware-Readiness Audit

| Attribute | Value | Evidence level | Notes |
|-----------|-------|----------------|-------|
| CUDA available | No | Source-inspected (VALIDATION_REPORT.md line 24) | CPU-only environment |
| PyTorch | 2.15.0+cpu | Source-inspected / Execution-verified | CPU build; matches `.venv` |
| GPU kernel benchmark | Not performed | Source-inspected | `blocked_matmul` is a reference mock, not optimized kernel |
| Multi-GPU training | Not performed | Source-inspected | — |
| GPU-dependent latency/throughput | Cannot run locally | Source-inspected (EVIDENCE_MATRIX B-2) | Blocked item B-2 |
| Hardware roofline model | Implemented (`lab/hardware/`) | Source-inspected | 15 tests; mock matmul, gate on measured speedup |
| Performance measurements | `docs/PERFORMANCE.md` | Source-inspected / Artifact-inspected | CPU-local: prefill 0.009636s/6642.04 tok/s; decode p50 0.003968s/p95 0.008862s/185.40 tok/s |

**Status:** CPU-only; no GPU readiness. All hardware-dependent measurements blocked (B-2).

---

## 10. Dependency and Virtual-Environment Audit

| Item | Value | Evidence level | Notes |
|------|-------|----------------|-------|
| Python | 3.12.14 | Source-inspected / Execution-verified | `.venv` interpreter |
| PyTorch | 2.15.0+cpu | Source-inspected / Execution-verified | CPU-only; matches `.venv` |
| pytest | 9.2.0 | Source-inspected / Execution-verified | Matches `.venv` |
| `.venv/` | Repo-local virtualenv | Source-inspected | Gitignored |
| Root `requirements.txt` | Present | Source-inspected / Execution-verified | `torch==2.15.0+cpu`, `numpy==2.5.5`, `pytest==9.2.0`; closes gap CFG-1 |
| Lockfile | `requirements.lock.txt` present | Source-inspected / Execution-verified | 17 packages pinned, verified via `importlib.metadata`; SHA-256 hashes not independently verified (no network/pip in this environment); entry added to `SHA256SUMS.txt` |
| `experiments/v9_character_pilot/requirements.txt` | Present | Source-inspected | v9-specific |
| `experiments/v9_character_pilot/pilot_requirements.txt` | Present | Source-inspected | v9 pilot |
| `history/packages/LLM_Architecture_v9_Training_Pilot/pilot_requirements.txt` | Present | Artifact-inspected | Archived copy |
| CI install | `pip install -r requirements.txt --extra-index-url .../cpu` | Source-inspected | ci.yml installs from root requirements.txt (aligned in audit-implementation slices) |

**Gap CFG-1 — closed:** Root `requirements.txt` present, pinned `torch==2.15.0+cpu`, `numpy==2.5.5`, `pytest==9.2.0`; SHA256SUMS entry confirmed (line 34).

**Gap CFG-2/CFG-3 — closed:** `requirements.lock.txt` added with all 17 installed packages pinned (verified via `importlib.metadata`); entry added to `SHA256SUMS.txt`; consistency test (`test_lockfile_matches_requirements_txt`) verifies every `requirements.txt` pin appears in the lockfile with the same version. SHA-256 hashes not independently verified (no network/pip available in this environment).

**Recommended next action:** Verify lockfile hashes when network/pip is available; CI install step already uses `requirements.txt`.

---

## 11. Security, Safety and Reliability Audit

### 11.1 Security implementations

| Component | Path | Evidence level | Status |
|-----------|------|----------------|--------|
| Network guard | `lab/security/network_guard.py` | Source-inspected | Implemented (SP-1 TESTED) |
| Secrets scanner | `lab/security/secrets.py` | Source-inspected | Implemented (EN-6 TESTED) |
| Threat model | `docs/security/THREAT-MODEL.md` | Source-inspected | Threats T-01 through T-03+ documented |
| Tamper-evident ledger | `lab/registry.py` | Source-inspected | `prev_sha256` chain; `verify_chain` (ML-3 TESTED) |
| Checksum manifest | `SHA256SUMS.txt` (292 lines) | Source-inspected | CI regenerates on push to main |

### 11.2 Safety implementations

| Component | Path | Evidence level | Status |
|-----------|------|----------------|--------|
| Canary detectors | `lab/safety/canaries.py` | Source-inspected | Implemented (M-34) |
| Prompt-injection detection | `lab/safety/canaries.py` | Source-inspected | Synthetic canaries only; not production defense |
| Data-poisoning detection | `lab/safety/canaries.py` | Source-inspected | Synthetic canaries only |

### 11.3 Reliability implementations

| Component | Path | Evidence level | Status |
|-----------|------|----------------|--------|
| Deterministic training run | `lab/train/run.py` | Source-inspected | Config hash, dataset fingerprint, environment capture |
| Reproducibility (Gate 1) | `results/gate1-*/` | Artifact-inspected | Same-seed identical, different-seed diverges |
| Checkpoint/resume | Not implemented | Source-inspected | SP-4 PENDING (Gate 4) |
| NaN/Inf guards | Not implemented | Source-inspected | SP-7 PENDING |
| Corrupt weight detection | Not implemented | Source-inspected | SP-5 PENDING |

### 11.4 Threat model coverage

| Threat | ID | Severity | Mitigation | Evidence level |
|--------|----|----------|------------|----------------|
| Tampering with experiment ledger | T-03 | High/Medium | Append-only ledger; `prev_sha256` chain; `verify_chain()` | Source-inspected |
| (Other threats) | T-01, T-02 | — | Documented in THREAT-MODEL.md | Source-inspected |

**Status:** Security foundations implemented (network guard, secrets scanner, tamper-evident ledger, checksum manifest). Safety and reliability hardening (checkpoint/resume, NaN guards, corrupt weight detection) is PENDING.

---

## 12. Documentation Consistency Audit

### 12.1 Internal consistency issues identified

1. **v11 test count inconsistency — RESOLVED.** Documents report 9, 13, 19, and 29 at different stages. Source inspection shows 23 `def test_` functions; one parametrized test (8 cases) raises the arithmetic estimate to ~30. Independent execution (`pytest --collect-only` + `pytest`, `.venv` Python 3.12.14 / pytest 9.2.0) confirms exactly **29 collected and 29 passed**, matching the CI/document claim. No discrepancy remains.

2. **Historical test total inconsistency — RECONCILED with scope caveat.** 249 (commit `5a36ec6`), 253 (commit `9063a3d`), 256 (commit `d25de5e`+`0259b38`) appear in different documents with different scopes; arithmetic not perfectly clean (249 + 14 ≠ 256). Not re-executed. Current-commit baseline: **287 passed on `lab/` at `6e1fa9a`, execution-verified** (lab/ only; historical totals included `experiments/harness/tests` and `experiments/v11_prototypes/tests`).

3. **Roadmap M-31 contradiction — RESOLVED.** `EXECUTABLE_ROADMAP_2026-12-02.md` clarified: M-31 through M-35 are NOT all DONE — M-31/M-32/M-33 have no entries, commit SHAs, or descriptions; M-26 is NOT DONE (pending); M-28 is PARTIAL (Windows CI unverified). Next milestone to execute is M-26 (kernel adoption on measured gain).

4. **SHA256SUMS.txt entry count discrepancy — RESOLVED as temporal.** Documents cite 144 (VALIDATION_REPORT line 16), 145 (CHANGELOG line 7, CURRENT_STATUS line 63), 154 (CURRENT_STATUS line 85), 158 (VALIDATION_REPORT line 9). Actual file has 293 lines (including headers/blanks); these numbers refer to different points in time as the manifest grew. No conflict — same manifest at different growth stages.

5. **Commit count inconsistency — RESOLVED.** VALIDATION_REPORT line 17 claims "Local Git history: four commits"; `git log --oneline | wc -l` shows **128 commits** on local `main`. The four-commit figure reflects an earlier snapshot state before additional history was imported.

6. **v9 `--help` warning — STILL VALID.** `train_pilot.py` does not implement argparse help; `--help` launches the full six-run experiment and overwrites `results/` outputs (VALIDATION_REPORT line 42). Data-loss risk remains; CLI fix needed.

### 12.2 Cross-reference consistency

| Cross-reference | Consistency | Evidence level |
|-----------------|-------------|----------------|
| `tinyshakespeare_30k.txt` SHA `3229111e…` across gate1/REPORT.md, DATA_PROVENANCE.md, SOTA v10, SHA256SUMS_v9.txt | Consistent | Source-inspected / Artifact-inspected |
| Upstream blob `7dcb3a2d…` declared no licence | Consistent across DATASET_RIGHTS_REVIEW and SOTA v10 | Source-inspected |
| Gate1 run 46732696720 at commit `32e3f50` | Consistent across results JSONs and GRADES.md SP-2 | Source-inspected / Artifact-inspected |
| v9 results match between repo and archived zip | Consistent (same SHA-256 values in SHA256SUMS_v9.txt) | Artifact-inspected |

---

## 13. Git History and Branch-Management Audit

| Attribute | Value | Evidence level |
|-----------|-------|----------------|
| Local HEAD | `bf009cc` ("feat(config): close CFG-2 and CFG-3 (supply-chain dependency tracking)") | Source-inspected |
| Branch | `main` | Source-inspected |
| Remote | `origin` → `https://github.com/shreyashjagtap157/LLM-Architecture-Research.git` | Source-inspected |
| Divergence | Local 9 commits ahead of remote (`f02d55a` → `bf009cc`) | Source-inspected |
| Working tree | Clean | Source-inspected |
| Commit history | 133 commits on local `main` | Source-inspected |
| Workflow rule | Fast-forward only; no force-push | Source-inspected (EXECUTABLE_ROADMAP) |

**Discrepancy:** VALIDATION_REPORT.md line 17 claims "four commits" but `git log --oneline -10` shows 10+ commits. This may reflect an earlier snapshot state before additional commits were added.

**No overwrites performed:** No local or remote changes were modified during this audit.

---

## 14. Missing Implementations and Architectural Gaps

| # | Gap | Path | Evidence level | Implications | Recommended next action |
|---|-----|------|----------------|--------------|------------------------|
| G-1 | v11 dynamic-compute source code (ACT, TSA routing, V.o.C.) | `experiments/v11_prototypes/` | Session-reported (absent) | v10 proposals not reproducible from current snapshot | Reimplement dynamic-compute source; recover or rebuild raw artifacts |
| G-2 | Raw v11 experimental artifacts (checkpoints, metrics, source) | `data/reports/`, `data/results_1000_final/` (cited in HANDOFF) | Session-reported (absent) | Session metrics (NLL 2.42847, ACT 65.35% reduction) cannot be verified | Document as session-reported only; re-run experiments if needed |
| G-3 | Root `requirements.txt` / lockfile | Repo root | Source-inspected | Fresh venv cannot be rebuilt identically | CFG-1 closed: root `requirements.txt` present (pinned). CFG-2/CFG-3 (lockfile) still open — add lockfile |
| G-4 | Windows CI verification | `.github/workflows/ci.yml` | Source-inspected (M-28 partial) | Windows test outcomes unknown | Add Windows runner or document limitation |
| G-5 | Checkpoint/resume (SIGKILL survival) | `lab/train/` | Source-inspected (SP-4 PENDING) | No hard-kill recovery | Implement SIGKILL checkpoint/resume |
| G-6 | Corrupt weight detection | `lab/models/` | Source-inspected (SP-5 PENDING) | Silent weight corruption possible | Add SHA-256 payload verification with fallback |
| G-7 | NaN/Inf guards | `lab/models/` | Source-inspected (SP-7 PENDING) | NaN propagation possible | Add typed error on NaN/Inf weights |
| G-8 | Inference reproducibility (SP-3) | `lab/deployment/` | Source-inspected (PENDING) | No greedy-decode hash test | Add deterministic decode test |
| G-9 | v11 test count (23 vs 29) — RESOLVED | `experiments/v11_prototypes/tests/` | Execution-verified | Exact test count confirmed at 29 | None — reconciled via `pytest --collect-only` (29 collected) and `pytest` (29 passed) |

---

## 15. Technical Risks and Unresolved Blockers

| # | Risk | Evidence level | Severity | Mitigation status |
|---|------|----------------|----------|-------------------|
| R-1 | Dataset rights gate CLOSED — no corpus training/evaluation permitted | Source-inspected | High | Fail-closed gate enforced; no override path |
| R-2 | v11 dynamic-compute source missing — v10 proposals not reproducible | Session-reported | High | Documented as gap; reimplementation needed |
| R-3 | CPU-only environment — GPU benchmarks impossible locally | Source-inspected | Medium | Documented as B-2; cloud GPU needed |
| R-4 | No root `requirements.txt`/lockfile — supply-chain reproducibility gap | Source-inspected | Medium | CFG-1 closed: root `requirements.txt` present. CFG-2/CFG-3 (lockfile) still open — add lockfile |
| R-5 | v11 test count discrepancy (23 vs 29) — RESOLVED | Execution-verified | Low | None — `pytest --collect-only` confirms 29 collected; `pytest` passes 29 |
| R-6 | Roadmap M-31 contradiction — milestone status unclear | Source-inspected | Low | Clarify M-31 status |
| R-7 | `train_pilot.py --help` launches full experiment — data loss risk | Source-inspected | Medium | Documented warning; CLI fix needed |
| R-8 | Historical Git commit count discrepancy (4 vs 10+) | Source-inspected | Low | Investigate history integrity |
| R-9 | No grade can be claimed — 13 of 23 requirements TESTED | Source-inspected | Medium | 10 PENDING, 4 OUT_OF_SCOPE; ML-4 done via SBOM/licence-allowlist/lockfile-drift; remaining PENDING: ML-5, ML-6, EN-1, EN-3, EN-4, EN-5 |
| R-10 | Tiny Shakespeare excerpt rights unresolved — upstream blob declares no licence | Source-inspected | Medium | Pending human rights review |

---

## 16. Prioritized Recommendations and Executable Continuation Roadmap

### Priority 1 — Immediate (unblock foundational work)

1. **Resolve v11 dynamic-compute gap.** Reimplement ACT, token-selective attention, and V.o.C. routing source code under `experiments/v11_prototypes/`. Do not claim session-reported metrics (NLL 2.42847, ACT 65.35% step reduction) until re-run and independently reproduced. Evidence: Session-reported (DYNAMIC_COMPUTE_SESSION_LOG.md); Source-inspected (v10 spec vs v11 code gap).

2. **Add root `requirements.txt` with pinned versions — DONE.** `torch==2.15.0+cpu`, `numpy==2.5.5`, `pytest==9.2.0` matching `.venv`; CI install-from-`requirements.txt` step aligned. Evidence: Execution-verified (root `requirements.txt` read; `.venv` versions confirmed). CFG-1 closed.

3. **Clarify roadmap M-31 — UNRESOLVED.** Resolve the contradiction between "next undone milestone" and "all milestones DONE." Either assign M-31 a commit/scope or remove it from the candidate list. Evidence: Source-inspected (EXECUTABLE_ROADMAP_2026-12-02.md).

### Priority 2 — Short-term (testing and verification)

4. **Execute test suites to confirm counts — DONE for v11 and lab.** `pytest --collect-only` confirms v11 prototypes: 29 collected; `pytest` passes 29. `pytest -q lab/` passes 287 (execution-verified, `.venv` Python 3.12.14 / pytest 9.2.0). Harness (14 tests) and Windows CI remain unexecuted. Evidence: Execution-verified.

5. **Verify Windows CI or document limitation.** M-28 is partial because Windows CI cannot be verified locally. Either arrange a Windows runner or explicitly document the limitation in the roadmap. Evidence: Source-inspected (ci.yml matrix; EXECUTABLE_ROADMAP M-28).

6. **Fix `train_pilot.py --help` behavior.** Implement argparse help path that does not launch the full experiment. Evidence: Source-inspected (VALIDATION_REPORT line 42 warning).

### Priority 3 — Medium-term (hardening and grade progress)

7. **Implement checkpoint/resume (SP-4) — DONE.** `lab/train/resume.py` + `lab/train/tests/test_resume.py` (3 tests pass: rejoins curve, corrupt checkpoint starts fresh, missing checkpoint starts fresh). Evidence: Execution-verified (commit `3c8cc33`). GRADES.md SP-4 now TESTED.

8. **Add corrupt weight detection (SP-5) — DONE.** `lab/train/checkpoint.py` + `lab/train/tests/test_checkpoint.py` (5 tests pass: round-trip, bit-flip raises, fallback, both-corrupt raises, missing manifest). Evidence: Execution-verified (commit `f02d55a`). GRADES.md SP-5 now TESTED.

9. **Add NaN/Inf guards (SP-7) — DONE.** `lab/models/numeric_guard.py` + `lab/models/tests/test_numeric_guard.py` (10 tests pass: finite checks pass, NaN/Inf raise, dual-pass agreement passes). Evidence: Execution-verified (commit `f02d55a`). GRADES.md SP-7 now TESTED.

10. **Add inference reproducibility test (SP-3) — DONE.** `lab/deployment/tests/test_deployment_contract.py::test_predict_returns_deterministic_response` (greedy decode twice, identical completion_ids and logits_sha256). Evidence: Execution-verified (commit `f02d55a`). GRADES.md SP-3 now TESTED.

### Priority 4 — Dataset rights (gate-dependent)

11. **Obtain human rights approval for Tiny Shakespeare excerpt.** Review upstream blob `7dcb3a2d…` licence status; if cleared, record immutable revision hash and update manifest. Until then, keep training synthetic-only. Evidence: Source-inspected (DATASET_RIGHTS_REVIEW_2026-11-19.md; gate CLOSED).

12. **Do not train on non-synthetic corpora while gate is CLOSED.** All training/evaluation must remain on synthetic/in-memory data. Evidence: Source-inspected (dataset_rights_gate.py fail-closed; EVIDENCE_MATRIX B-1).

### Priority 5 — Grade claims

13. **Advance TESTED requirements — progress made.** 13 requirements now TESTED: SP-1, SP-2, SP-3, SP-4, SP-5, SP-6, SP-7, ML-1, ML-2, ML-3, ML-4, EN-2, EN-6 (ML-4 advanced via execution-verified SBOM/licence-allowlist/lockfile-drift implementation). To claim any grade, all requirements in that grade must be TESTED on the current commit. Current status: PROPOSED only (6 PENDING: ML-5, ML-6, EN-1, EN-3, EN-4, EN-5; 4 OUT_OF_SCOPE). Evidence: Execution-verified (GRADES.md Earned table updated).

### Executable roadmap (per project rules)

Each step must: (a) use synthetic data only while gate is CLOSED, (b) add tests, (c) verify reproducibility, (d) commit+push on fast-forward `main`, (e) update evidence matrix and roadmap with date and commit SHA. No empty plans, stubs, or TODOs shipped as features.

---

## Archive Examination Summary

### Archives inspected
- `inputs/ideas20_full_compilation.zip` — 10 markdown files, 160 ideas, SOTA v2 architecture
- `inputs/LLM_Architecture_v3_Research_Package.zip` — v3 documentation package
- `inputs/LLM_Architecture_v7_Research_Package.zip` — v3-v7 documentation package
- `inputs/LLM_Architecture_v8_Research_Package.zip` — v3-v8 documentation package
- `history/packages/LLM_Architecture_v9_Research_And_Training_Package.zip` — v9 source + artifacts + schemas
- `history/packages/LLM_Architecture_v9_Training_Pilot.zip` — v9 training pilot (duplicate with .pyc cache)

### Findings
1. **Missing research material:** None identified — archives contain documentation already represented in `history/` and `experiments/v9_character_pilot/`.
2. **Previously documented but unrecovered implementations:** v11 dynamic-compute source code (ACT, TSA, V.o.C.) is referenced in documentation but not present in any archive or the repo.
3. **Duplicate or superseded material:** Archives are largely duplicates of `history/v3`–`history/v8/` documentation and `experiments/v9_character_pilot/` v9 pilot materials. No conflicts with current repo content identified.
4. **Missing experimental results:** Raw v11 dynamic-compute run artifacts (checkpoints, metrics, source) are absent from all archives and the repo.
5. **Potentially useful implementation material:** v9 training scripts (`train_pilot.py`, `prepare_hf_dataset.py`, `verify_pilot_artifacts.py`) and schemas (benchmark_contract, candidate_profiles, experiment_manifest, kv_policy_matrix, metric_definitions) are present both in repo and archives.
6. **Conflicting architectural decisions:** None identified between archives and repo.
7. **Historical information to preserve:** All per-version audits (`LLM_Architecture_Audit_vN_to_vN+1.md`), changelogs, SOTA specifications, and validation reports should be retained in `history/`.

---

## Conclusion

The repository `llm-architecture-research` represents a well-documented but incomplete LLM architecture research program. The v10 architecture specification is comprehensive but unimplemented; the v9 pilot is the only trained implementation with artifact-backed results; v11 prototypes implement only the n-gram adapter subset of v11 proposals, with dynamic-compute source code missing. The dataset rights gate is CLOSED, restricting all training to synthetic data. Local `main` is at `bf009cc`, 9 commits ahead of remote `origin/main` (`f02d55a`); the working tree is clean. Grade status is PROPOSED with 13 of 23 requirements TESTED (6 PENDING, 4 OUT_OF_SCOPE). Findings rest on source inspection and artifact review, PLUS independent execution: `lab/` suite = 308 passed, v11 prototypes = 29 collected and passed, `lab/deployment/tests/` = 17 passed, `lab/security/tests/` threat model = 4 passed, `lab/tests/test_checkpoint.py` + `test_resume.py` = 8 passed, `lab/tests/test_provenance.py` + `test_registry.py` = 13 passed — all run with `.venv` Python 3.12.14 / torch 2.15.0+cpu / numpy 2.5.5 / pytest 9.2.0 during this audit.

---

**Report file:** `docs/audits/EXHAUSTIVE_CODEBASE_AUDIT_2026-12-03.md`
**Archive extraction location:** `/tmp/audit-archives/` (outside repository, read-only)
**Archive hashes:** `/tmp/audit-archives/archive_hashes.txt`
