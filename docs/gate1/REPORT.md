# Gate 1 — reproducibility report

**Verdict: passed** on commit `32e3f50` ([run 46732696720](https://github.com/shreyashjagtap157/LLM-Architecture-Research/actions/runs/46732696720)).
This is the first registry row whose artifacts are committed and whose numbers
come from a CI run rather than a session report.

## What was run

`experiments/harness/configs/gate1_repro.json`: a character-level decoder-only
transformer, 3 layers, 4 heads, d_model 192, block 128, batch 8, AdamW at 3e-3,
120 steps over a 29,926-character public-domain Shakespeare excerpt with
positional 80/10/10 splits.

Five jobs, all started at 20:00:11Z: harness property tests, three trainings
(seed A twice in separate processes, seed B once), then a verify job that waited
only on the trainings.

| | Value |
|---|---|
| Parameters | 1,370,688 (within the 1–10 M Gate 1 band) |
| Training tokens | 122,880 (120 steps x 8 x 128) |
| Train loss, step 1 → 120 | 4.0911 → 2.6659 |
| Validation loss, seed A | 2.60386 |
| Validation loss, seed B | 2.68515 |
| Same-seed curve max abs delta | **0.0** (tolerance 5e-6) |
| Same-seed validation delta | 0.0 |
| Weight hashes across the two processes | identical (`ceb571f4…`) |
| Different-seed curve max abs delta | 0.4307 (threshold 1e-3) |
| Training wall-clock per job | 17.6 s, 18.1 s, 10.8 s |
| Whole workflow, start to last step | 77 s |

Provenance: config SHA-256 `73c88c34…`, dataset manifest SHA-256 `d78f4901…`,
corpus bytes SHA-256 `3229111e…` (the excerpt committed under
`experiments/v9_character_pilot/`), torch 2.10.0+cpu, Python 3.12.16, 1 thread.
Raw records: `results/gate1-46732696720/`; ledger row:
`experiments/registry.jsonl`.

## What this proves

- SP-2 is now `TESTED` on this commit: with a fixed config, seed and runner
  image, two independent processes produce the same loss curve to the last
  logged digit, and identical weights.
- The recipe trains: loss falls 4.09 → 2.67 over 120 steps in under 20 s on a
  free CPU runner, so a 3-seed ablation fits comfortably in the budget.
- The three trainings and the property tests run concurrently, so gate cost is
  set by the slowest job (~50 s) rather than the sum.

## What it does not prove

- Nothing about model quality. 2.60 validation loss on a 24 KB corpus is a
  convergence check, not a useful model; the test split was not evaluated.
- No cross-machine claim. Bitwise equality here is same-config, same-seed,
  same-image; a different CPU or torch build is allowed to differ.
- No architecture claim. This is the plain transformer control that any Gate 2
  candidate must match or beat at equal parameters and tokens.
- No grade beyond SP-2. Space, military and enterprise requirements in
  `docs/requirements/GRADES.md` are still `PENDING`.

## Observations for Gate 2

- The corpus is small and its rights review is still `pending` in the archived
  manifest. Gate 2 should move to TinyStories with a recorded licence, hashed on
  download in CI, rather than inherit this excerpt by default.
- At 120 steps the curve is still improving noisily, so Gate 2 comparisons need
  loss at a fixed token budget plus variance across seeds, not a single endpoint.
