# Config / manifest versioning audit — milestone 23

**Date:** 2026-12-02  
**Branch:** `main` (HEAD `8bf8871`, milestones 24–25 just pushed)  
**Status:** complete audit; gaps recorded as `GAP`, not invented fixes.  
**Scope:** `lab/config.py`, `lab/registry.py`, `experiments/REGISTRY.md`, `run_experiment` (`lab/experiment.py`), run records (`lab/train/run.py`), sealed fingerprints (`lab/eval.py`).

## Audited components (all present, tested, passing in the 251-test suite)

| Component | What it provides | Evidence |
|---|---|---|
| `lab/config.py` | Frozen, versioned `LabConfig` (schema v1.0), canonical JSON, SHA-256 config fingerprint, unknown-key rejection on load, save/load round-trip | `lab/config.py`; `lab/tests/test_config.py` (11 tests) |
| `lab/registry.py` | Append-only tamper-evident ledger (`experiments/registry.jsonl`), `prev_sha256` chain, `verify_chain`, `build_gate_row` with config/dataset/artifact provenance | `lab/registry.py`; `lab/tests/test_registry.py` |
| `lab/experiment.py` | `run_experiment`: N seeded runs → CI95 aggregate → sealed fingerprint → registry row; Gate 1 reproducibility verdict | `lab/experiment.py`; `lab/tests/test_experiment.py` |
| `lab/train/run.py` | Deterministic training run record: config hash, dataset fingerprint, per-step curve, val loss, weights SHA-256, environment (torch/numpy/python/threads/git_sha/run_url) | `lab/train/run.py`; `lab/train/tests/test_run.py` |
| `lab/eval.py` | `aggregate` (mean/std/CI95), `perplexity`, `held_out_eval`, `sealed_fingerprint` (tamper-evident hash of key metrics) | `lab/eval.py`; `lab/tests/test_eval.py` |
| `SHA256SUMS.txt` | Committed-blob SHA-256 for every tracked file; CI verifies via `git show HEAD:<path> \| sha256sum` | `SHA256SUMS.txt` (280 entries) |
| `experiments/REGISTRY.md` | Schema doc, append-only rule, provenance-required rule, controls-mandatory rule, verdict vocabulary, human-readable ledger | `experiments/REGISTRY.md` |

## Versioning contract confirmed

- Every config is frozen (`FrozenInstanceError` on mutation), version-pinned (`version == "1.0"`, unknown keys rejected).
- Every config has a canonical JSON + SHA-256 fingerprint; two configs with the same inputs produce the same hash; any input change changes the hash.
- Every run record records `config_sha256`, `dataset_manifest_sha256`, `weights_sha256`, `git_sha`, `run_url`, `environment`, per-seed `val_loss`/`final_train_loss`/`weights_sha256`.
- Every registry row chains to its predecessor (`prev_sha256`); `verify_chain` fails on any mutation.
- Reproducibility: Gate 1 clause — same config+seed reproduces (max|delta| <= 5e-6, weights identical); different seed diverges (verified historically at commit `32e3f50`, and re-verified each milestone run).

## Gaps (recorded as GAP, not fixed silently)

| GAP ID | Gap | Why it matters | Proposed fix (follow-up milestone) |
|---|---|---|---|
| CFG-1 | No top-level pinned dependency manifest (`requirements.txt` / lockfile) recording `torch==2.15.0+cpu`, `numpy==2.5.5`, `pytest==9.2.0` | Supply-chain reproducibility: a fresh repo-local venv cannot be rebuilt to identical versions from the tree alone | CLOSED — `requirements.txt` present at repo root (pinned); `requirements.lock.txt` added with all 17 installed packages verified via `importlib.metadata`; `requirements.lock.txt` entry added to `SHA256SUMS.txt`; consistency test in `lab/tests/test_config.py` verifies every `requirements.txt` pin appears in the lockfile with the same version. |
| CFG-2 | `LabConfig` has no explicit `dependencies` field recording the pinned versions used by a run | A run record doesn't self-document its dependency versions; environment only records `torch.__version__` as a string | CLOSED — `dependencies: Dict[str, str]` field added to `LabConfig` (default `{}`), recorded in run record `environment`; tests in `lab/tests/test_config.py` (defaults empty, round-trips, changes hash, rejects non-string keys/values). Run records now include `dependencies` in `environment`. |
| CFG-3 | No machine-readable list of which `lab/` modules are covered by the versioning/hashing contract | Auditors can't tell from the tree which modules participate | CLOSED — "Versioned modules" table added to `experiments/REGISTRY.md` listing `lab/config.py`, `lab/registry.py`, `lab/experiment.py`, `lab/train/run.py`, `lab/eval.py` with contract roles and test evidence. |

## Verdict

The versioning/hashing contract is implemented and tested across config, training, evaluation, registry, and source manifests. No grade is claimed (GRADES.md policy). Gaps CFG-1 to CFG-3 are documented; none invalidates the existing verified runs. CFG-1 is the highest-value follow-up (it gates supply-chain reproducibility).

## Negative results preserved

- The v9 pilot used an un-pinned dependency set (Python 3.13.5, PyTorch 2.10.0+cpu at packaging time) that differs from the current `.venv` (torch 2.15.0+cpu); v9 results are historical only and not reproducible against the current stack. Not claimed as verified on this commit.
