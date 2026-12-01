# Contributing

Branch policy (from `HANDOFF.md`): continue on `main`; inspect its live head before each change and use fast-forward-only updates. Never force-push.

## Anti-goals (binding)

1. Never describe a session-reported number as reproduced. Only registry rows with committed artifacts count.
2. Never bundle ablations into one "improved" model; each lever is a separate experiment.
3. Never claim a grade (SOTA, enterprise, space, military or similar) without its test suite passing on the current commit. Until then it is a `[PROPOSED]` tag at best.
4. Never satisfy the dataset-rights gate by mechanically filling fields; the gate's own README forbids it and a pass attests only that attestations are present.
5. Never delete failed runs; they are recorded in `experiments/registry.jsonl` with their failure mode.

## How to add an experiment

1. Add the model/control code under `src/` or `experiments/` with property tests (causality, parameter matching, state reset) before any training.
2. Run through the single entry point with an explicit config, seeds and output directory; raw outputs are immutable.
3. Append one JSON object per run to `experiments/registry.jsonl` following the schema in `experiments/REGISTRY.md`, with provenance (commit SHA, dataset manifest hash) and the verdict.
4. Update the ledger table in `experiments/REGISTRY.md` and, for promoted candidates, write `CANDIDATE_<name>.md` with hypothesis, prior-art verdict, controls, results and the earned evidence tag.

## Licensing

Code is MIT (`LICENSE-CODE`); project-authored documentation is CC BY 4.0 (`LICENSE-DOCS`). `inputs/` and third-party material are excluded; see `NOTICE.md`.
