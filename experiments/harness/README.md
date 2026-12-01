# Gate 1 harness

One question: can this repository train a small language model on a CI runner and
reproduce the same loss curve twice from the same seed? Until the answer is yes,
no architecture result is worth recording.

It answered yes on commit 32e3f50: see docs/gate1/REPORT.md.

## Commands

    make experiment CONFIG=experiments/harness/configs/gate1_repro.json SEED=20261118
    make gate1     # three runs plus the verdict, locally
    make test      # property tests only

Direct equivalents:

    python -m experiments.harness.cli train  --config CONFIG --seed N --output RUN.json
    python -m experiments.harness.cli verify --a1 RUN --a2 RUN --b RUN --out VERDICT.json
    python -m experiments.harness.cli record --verdict VERDICT --a1 RUN --a2 RUN --b RUN ...

## What a run records

config and its canonical config_sha256, the corpus fingerprint and its manifest
hash, the per-step loss curve, validation loss, parameter count, a SHA-256 over
the final weights, wall-clock, and the runner environment including the git SHA
and CI run URL. A registry row is built only from that record, so no number can
enter the ledger without its provenance.

## The clause

Two runs, same config and seed, in separate processes:

- every logged train loss must agree within 5e-6 absolute, and validation loss
  with it (weights_sha256_identical is reported as a diagnostic, not a pass
  condition);
- a third run with a different seed must move the curve by at least 1e-3, so a
  loop that ignores the seed cannot pass.

Cross-machine bitwise equality is not claimed. The contract is same config, same
seed, same runner image.

## What a green run proves, and what it does not

It proves the recipe is deterministic under the harness's pinned settings and
that this runner can train the 1.37M-parameter baseline inside the budget. It
does not prove the model is good, that the architecture is interesting, or that
any grade requirement in docs/requirements/GRADES.md is met beyond SP-2.

## Files

| File | Role |
|---|---|
| config.py | the frozen config and its canonical hash |
| data.py | corpus loading, positional splits, fingerprints |
| model.py | the baseline decoder-only transformer (the control) |
| train.py | determinism pinning, training loop, run record |
| verify.py | the Gate 1 clause and its failure modes |
| registry.py | append-only ledger rows |
| cli.py | the single entry point |
| configs/gate1_repro.json | the Gate 1 recipe |
| tests/ | property tests |
