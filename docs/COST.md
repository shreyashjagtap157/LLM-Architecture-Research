# CI compute budget

GitHub Actions is the only compute for this project. No Colab, no notebook runs
reported as results, no paid cloud, no rented GPUs. Every number in the
repository must be traceable to a run linked from the experiment registry.

## Rules

1. Target under 20 minutes per job on a standard public-repo runner (2 vCPU,
   about 7 GB RAM, 6 hour hard cap). Design experiments to fit; do not queue a
   run you expect to exceed the budget and hope.
2. Cache pip wheels and datasets. Download public corpora inside the job, hash
   them on arrival, never commit the raw data.
3. Matrix over seeds, not over model size. A headline claim needs at least five
   seeds per `experiments/REGISTRY.md`; a screening claim may use fewer only if
   the row says so.
4. Every job writes its own wall-clock into its artifact. The ledger below is the
   record of what we actually spent.
5. A run that fails is still a run: it is recorded in
   `experiments/registry.jsonl` with its failure mode, never deleted
   (`CONTRIBUTING.md` anti-goal 5).

## Ledger

Cost uses the public-repo Linux runner rate of $0.008/minute as the reference
figure for EN-3. Wall-clock is taken from the workflow run itself.

| Date (UTC) | Workflow | Purpose | Wall-clock | Est. cost | Run |
|---|---|---|---|---|---|
| 2026-12-01 | CI | v9 + v11 test suites, commit a89b46cb | see run | see run | run 46710636056 |

Gate 1 and later training runs append their rows here when they land.
