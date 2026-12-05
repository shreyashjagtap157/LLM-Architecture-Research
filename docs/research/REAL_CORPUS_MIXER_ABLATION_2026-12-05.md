# Real-corpus mixer ablation — dense vs GQA vs MLA (TinyStories)

**Date:** 2026-12-05
**Experiment IDs:** `lab-real-mixer-{dense,gqa,mla}-001`
**Code:** `run_real_corpus_mixer_ablation.py`, `benchmark_mixer_decode.py`
**Queue item:** R-1 (see `RESEARCH_QUEUE_2026-12-05.md`)

## Question

The GQA and MLA mixers previously beat / matched dense only on the synthetic
markov corpus (E-28, E-29, E-31). Do those results survive on real text, and do
the serving properties they target (KV-cache size, decode speed) actually
materialize at SLM scale?

## Setup

| Item | Value |
|------|-------|
| Corpus | roneneldan/TinyStories rev `f54c09fd23315a6f9c86f9dc80f725de7d8f9c64` |
| Split | 360,000 train / 40,000 val characters (bounded prefix) |
| Tokenizer | character-level, vocab 76 |
| Model | 4 layers, 6 heads, d_model 192, block 256, dropout 0, tied embeddings |
| Training | batch 32, 400 steps, lr 3e-3, grad clip 1.0, eval 20 batches |
| Device | RTX 3050 Laptop, CUDA, 2 CPU cores, below-normal priority |
| Seeds | screening `[7, 8, 7]`; replication `[7, 8, 9, 10, 11]` |
| Dense | MHA, 1,842,048 params, 1536 KV bytes/position |
| GQA | `n_kv_head=1`, 1,594,752 params, 256 KV bytes/position |
| MLA | `d_c=96`, 1,766,784 params, 384 KV bytes/position |

## Screening run — 3 runs per arm (repeat seed 7)

| Arm | Val loss mean | Std | CI95 | Decode (arm-end) |
|-----|---------------|-----|------|------------------|
| dense | 2.2377 | 0.0040 | [2.2332, 2.2422] | 156.2 tok/s |
| gqa | 2.2588 | 0.0000 | [2.2588, 2.2588] | 56.2 tok/s |
| mla | 2.0867 | 0.1197 | [1.9513, 2.2221] | 119.6 tok/s |

The repeated seed 7 reproduced identical weights and val loss for all three
arms (`evidence_tag` = reproduced, max |delta| = 0.0). The MLA CI is invalid as
a confidence interval because two of the three samples are the same seed; the
wide spread is seed variance, not run noise. GQA's near-zero spread is also a
two-distinct-seed artifact. This run is a screen, not a verdict.

## Replication — 5 distinct seeds, dense vs MLA

| Seed | Dense | MLA | MLA − dense |
|------|-------|-----|-------------|
| 7 | 2.2400 | 2.0176 | −0.2224 |
| 8 | 2.2331 | 2.2249 | −0.0082 |
| 9 | 2.2254 | 2.1822 | −0.0432 |
| 10 | 2.2489 | 1.9604 | −0.2885 |
| 11 | 2.2639 | 1.8833 | −0.3806 |
| **Mean** | **2.2423** | **2.0537** | **−0.1886** |

- Dense: std 0.0149, CI95 [2.2292, 2.2553]
- MLA: std 0.1456, CI95 [1.9260, 2.1813]
- MLA beats dense on **5 of 5 paired seeds** (one-sided sign test p = 0.031).
- MLA uses 4× less KV cache per position (384 vs 1536 bytes) and 75,264 fewer
  parameters.
- MLA has much higher seed variance. Seed 8 is only 0.008 better than dense;
  seeds 10/11 are dramatically better. The cause is not yet established
  (initialization sensitivity is the leading hypothesis).

## Decode-speed re-measurement

The arm-end tokens/sec numbers above are not comparable: they were measured
once per arm after training, with a growing 1-token prompt, so thermal state
and sequence length leaked into the result. `benchmark_mixer_decode.py` reloads
the seed-7 checkpoints, uses a fixed 64-token prompt, alternates arm order over
3 rounds, and reports the median:

| Arm | Batch 1 | Batch 8 |
|-----|---------|---------|
| dense | 52.2 tok/s | 52.4 tok/s |
| gqa | 50.3 tok/s | 49.4 tok/s |
| mla | 48.5 tok/s | 46.8 tok/s |

All three are within the observed round-to-round spread (44–64 tok/s). At this
scale, naive decode speed does **not** distinguish the mixers; the earlier
156 / 56 / 120 tok/s figures are discarded as measurement artifacts.

## Verdict

| Arm | Decision | Reason |
|-----|----------|--------|
| Dense | keep as control | stable, tight seed variance, large KV |
| MLA | **KEEP as candidate preferred mixer** | 5/5 paired wins, −0.189 mean val loss, 4× smaller KV, speed within noise |
| GQA | **REJECT for this configuration** | val loss worse than dense (2.2588 vs 2.2377), speed within noise; KV saving is real but does not pay for itself here. Revisit at long context / batched serving with an optimized cache. |

No state-of-the-art or general-superiority claim is made (§5.4). The evidence is
for a 1.77–1.84M parameter character-level model on 400 KB of TinyStories.

## Limitations and next test

- 400 steps, 400 KB corpus subset, character-level; longer training may change
  the ranking.
- MLA seed variance is unexplained and must be characterized before MLA becomes
  the canonical default.
- No KV-cached serving benchmark yet; bytes/position is calculated, not measured
  under a real cache implementation.
- Next: R-1c — dense vs MLA at 2,000 steps on the same corpus and 5 seeds; if
  the gain persists, promote MLA in `build_model` defaults and update the v10
  architecture record. If it disappears, record a negative result and revert to
  dense.
