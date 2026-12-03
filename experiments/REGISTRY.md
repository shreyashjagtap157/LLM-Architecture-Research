# Experiment registry

This directory holds the durable, machine-readable record of every architecture experiment run in this repository: candidates tested, controls, budgets, results and verdicts, **including failures and negative results**.

## Files

- `registry.jsonl` — one JSON object per run, append-only. Never edit or delete existing lines.
- `REGISTRY.md` — this file: schema, rules, and the human-readable ledger of promoted/rejected candidates.

## Rules

1. **Append-only.** A re-run is a new line, never an edit of an old one.
2. **Provenance required.** Every line records the Git commit SHA at launch, the dataset manifest hash, the exact config and seeds. A line without provenance is invalid.
3. **No session-reported numbers.** Only runs whose raw artifacts are committed under `results/<experiment_id>/` may be marked as reproduced. Numbers reported in past conversations remain `session_reported` forever unless re-run.
4. **Controls are mandatory.** Dense P0, a smoothed bigram/Kneser-Ney n-gram control, a parameter-matched wider FFN, and any comparison-specific controls must be part of the same budget envelope (parameters, activated FLOPs, optimizer state, training tokens, batch order, wall-clock).
5. **Seeds.** At least five seeds for any headline claim; per-seed deltas, mean, standard deviation and confidence intervals are recorded.
6. **Selection discipline.** Model selection uses validation only; test is evaluated once after the configuration is frozen.
7. **Verdict vocabulary:** `promoted` | `not_promoted` | `inconclusive` | `rejected`. Evidence tags follow the v10 specification vocabulary.

## Run record schema (one JSON object per line in registry.jsonl)

```json
{
  "experiment_id": "g1-ngram-adapter-ts-sub-003",
  "date_utc": "2026-12-14T09:30:00Z",
  "gate": "gate1_ngram_adapter",
  "candidate": "pair_ngram_adapter",
  "hypothesis": "Hashed pair adapter beats parameter-matched wider FFN on TinyStories subword",
  "commit_sha": "<git hash at launch>",
  "dataset": {"name": "tinyStories", "revision_sha": "<sha>", "manifest_hash": "<sha>", "rights_use": "research_training"},
  "controls": ["dense_p0", "kneser_ney_trigram", "wider_ffn_matched", "embedding_matched"],
  "budget": {"params": 1048576, "train_tokens": 50000000, "seeds": [1, 2, 3, 4, 5]},
  "results": {"per_seed": [], "mean_delta": 0.0, "std": 0.0, "ci95": []},
  "verdict": "promoted | not_promoted | inconclusive | rejected",
  "evidence_tag": "[EMPIRICALLY VALIDATED at 1M scale]",
  "artifacts": "results/g1-ngram-adapter-ts-sub-003/"
}
```

## Versioned modules

Modules that participate in the config/manifest versioning and hashing contract (frozen config, SHA-256 fingerprints, tamper-evident provenance):

| Module | Contract role | Evidence |
|---|---|---|
| `lab/config.py` | `LabConfig`: frozen, version-pinned config with canonical JSON and SHA-256 fingerprint; unknown-key rejection | `lab/tests/test_config.py` |
| `lab/registry.py` | Append-only tamper-evident ledger (`prev_sha256` chain, `verify_chain`, `build_gate_row`) | `lab/tests/test_registry.py` |
| `lab/experiment.py` | `run_experiment`: N seeded runs → CI95 aggregate → sealed fingerprint → registry row | `lab/tests/test_experiment.py` |
| `lab/train/run.py` | Deterministic training run record (config hash, dataset fingerprint, weights SHA-256, environment incl. dependencies) | `lab/train/tests/test_run.py` |
| `lab/eval.py` | `aggregate` (mean/std/CI95), `perplexity`, `held_out_eval`, sealed fingerprint | `lab/tests/test_eval.py` |

## Ledger

| Date | Experiment | Candidate | Verdict | Evidence tag | Notes |
|---|---|---|---|---|---|
| 2026-11-18 | v9 pilot (2 seeds, 30 KB excerpt) | P1 GDN-2-inspired hybrid | not_promoted | feasibility only | Beat P0 but lost to smoothed bigram; see `experiments/v9_character_pilot/TRAINING_PILOT_REPORT_v9.md` |
| 2026-11-19 | session dynamic-compute experiments (V11) | pair/N-gram adapter, ACT, TSA, V.o.C. | session_reported | not reproducible | Raw artifacts missing from snapshot; rebuild then re-run before any claim. See `docs/research/DYNAMIC_COMPUTE_SESSION_LOG.md` |
| 2026-12-02 | lab-det-synthetic-001 | dense_decoder_synthetic | promoted | [REPRODUCED: same-seed curve max|delta|=0.000e+00 <= tolerance 5.0e-06] | Synthetic repeating-pattern corpus, Gate 1 clause passed; see `results/lab/det1/` and `lab/train/` |
