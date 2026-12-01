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
6. Prefer concurrent jobs to sequential ones. The Gate 1 workflow runs its three
   trainings and the property tests in parallel, so the gate costs one training's
   wall-clock rather than four.

## Ledger

Cost uses the public-repo Linux runner rate of $0.008/minute as the reference
figure for EN-3. Wall-clock is taken from the workflow run itself; "job sum" is
what the run would have cost if the jobs had been sequential.

| Date (UTC) | Workflow | Purpose | Wall-clock | Job sum | Est. cost | Run |
|---|---|---|---|---|---|---|
| 2026-12-01 | CI | v9 + v11 test suites, commit a89b46cb | 2m 03s | 2m 03s | $0.016 | 46710636056 |
| 2026-12-01 | Research artifact validation | checksum manifest + v9/v11 regression, commit 32e3f50 (failed: push race) | 1m 47s | 1m 47s | $0.014 | 46732696549 |
| 2026-12-01 | Gate 1 reproducibility | 1.37M-param baseline, 3 trainings + property tests + verify, commit 32e3f50 | **1m 17s** | ~2m 59s | $0.010 | 46732696720 |

Gate 1's measured training cost, per job: 17.6 s, 18.1 s and 10.8 s of training
behind ~25 s of dependency installation and runner setup.
