# Agent Status Log — Continuous Research Mission

**Repository:** https://github.com/shreyashjagtap157/LLM-Architecture-Research  
**Branch:** `main`  
**Canonical commit:** `797b444` (pushed to origin/main)  
**Started:** 2026-12-05  
**Active objective:** `Master Project Goal with Checkpointing.txt` (22-section continuous research mission)

---

## Current stage status

**Active research question:** Does the MLA attention mixer maintain its quality advantage over dense MHA at longer training horizons (2,000 steps vs 400 steps) on TinyStories, and does it survive full 5-seed replication?

**Exact next planned action:** Wait for background CPU job `runs/real-corpus-mixers-cpu-lite/` (dense vs MLA, 200 steps, seeds [7,8,7]) to complete, then run the 2,000-step replication on GPU when charging. After R-1c settles, proceed to R-2 (tokenizer: character vs BPE at matched parameter budget).

---

## Completed subtasks and intermediate milestones

| ID | Subtask | Status | Evidence |
|----|---------|--------|----------|
| R-0 | Dense decoder feasibility on TinyStories (GPU, 400 steps, seeds 7/8) | DONE | `runs/real-corpus/seed_7.json`, `seed_8.json`; val_loss 2.240 / 2.233 |
| R-1 | Real-corpus mixer ablation (dense vs GQA vs MLA), 3 + 5 seeds | DONE | `docs/research/REAL_CORPUS_MIXER_ABLATION_2026-12-05.md`; MLA 5/5 paired wins |
| E-35 | Evidence matrix row added for mixer ablation | DONE | `docs/research/EVIDENCE_MATRIX_2026-12-02.md` row E-35 |
| RESEARCH_QUEUE | Persistent experiment queue created (R-0..R-10) | DONE | `docs/research/RESEARCH_QUEUE_2026-12-05.md` |
| CPU-on-battery mode | `LAB_FORCE_CPU=1` in `get_device()`; `--cpu` flag on mixer ablation | DONE | `lab/train/run.py`, `run_real_corpus_mixer_ablation.py` |
| Power check | `scripts/check_power_status.ps1` + `docs/research/POWER_RULE_2026-12-05.md` | DONE | checked battery: discharging (status=1) → CPU this session |
| BPE tokenizer | Pure-Python BPE tokenizer, round-trip encode/decode verified | DONE | `lab/data/bpe.py`; smoke test: vocab cap, merges, round-trip OK |
| BPE tokenizer tests | 9 property tests, all pass | DONE | `lab/data/tests/test_bpe.py` (9/9) |
| Tokenizer comparison script | `run_real_corpus_tokenizer_comparison.py` created, non-training path smoke-tested | DONE | BPE model + char model both construct correctly |
| Experiment ledger | 4 new chained rows added (chain valid, 9 total rows) | DONE | `experiments/registry.jsonl` |
| Test suite gate | 533 passed, 2 pre-existing licence failures (not regressions) | DONE | `pytest -q lab/ experiments/ --ignore=experiments/v9_character_pilot` |
| Roadmap update | M-39/M-40/M-41 added, candidates M-42/M-43/M-44, date 2026-12-05 | DONE | `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` |
| Status log | Section 21.1 dedicated agent status log | DONE | `AGENT_STATUS_LOG.md` |

**Latest push:** `81e8619` on `origin/main`.


## Verified outputs

**Mixer ablation (R-1), 5 distinct seeds [7,8,9,10,11], 400 steps, GPU:**

| Arm | Params | Val loss mean | Std | CI95 | KV bytes/position | Decode tok/s (fair benchmark) |
|-----|--------|---------------|-----|------|-------------------|-------------------------------|
| dense | 1,842,048 | 2.2423 | 0.0149 | [2.2292, 2.2553] | 1536 | 52.2 |
| mla | 1,766,784 | **2.0537** | 0.1456 | [1.9260, 2.1813] | **384** | **48.5** |
| gqa | 1,594,752 | 2.2588 | ~0 | [2.2588, 2.2588] | 256 | 50.3 |

- MLA beat dense on 5/5 paired seeds (paired delta −0.1886, sign test p = 0.031).
- MLA uses 4× smaller KV cache (384 vs 1536 bytes/position) and 75,264 fewer params.
- MLA seed variance is high (std 0.1456 vs 0.0149) — cause not yet established.
- Fair decode benchmark: all arms within noise (44–64 tok/s); earlier arm-end tok/s discarded as artifact.

**Verdict (R-1):** MLA = KEEP as candidate preferred mixer; GQA = REJECT for this config; dense = control.

**BPE tokenizer smoke test:** vocab cap works, deterministic merges, round-trip encode/decode OK, model construction works for both BPE (vocab 40 → 27,136 params) and char (vocab 76 → 28,288 params).

**Screening run (R-1c-lite, 200 steps, seeds [7,8]) — COMPLETE:**

| Arm | Seed | Val loss | Wall time | Device | Notes |
|-----|------|----------|-----------|--------|-------|
| dense | 7 | 2.3218 | 820s | CPU (LAB_FORCE_CPU=1) | true CPU |
| dense | 8 | 2.3320 | 848s | CPU (LAB_FORCE_CPU=1) | true CPU |
| mla | 7 | 2.2525 | 32s | GPU (--cpu flag only, no LAB_FORCE_CPU=1) | ran on GPU despite flag |
| mla | 8 | 2.3222 | 27s | GPU (--cpu flag only, no LAB_FORCE_CPU=1) | ran on GPU despite flag |

Mean: dense ~2.3269 (CPU), MLA ~2.2873 (GPU). **NOT a fair comparison** — MLA ran on GPU despite --cpu flag because `LAB_FORCE_CPU=1` was not set; `get_device()` returned CUDA. Bug noted: `--cpu` flag sets config device=cpu but `train_run` uses `get_device()` which checks `LAB_FORCE_CPU` env var, not the config.

CPU training confirmed working at 2 cores below-normal priority (~14 min/seed at 200 steps, true CPU). MLA seed variance remains high (2.2525 vs 2.3222).

Definitive R-1c (2,000 steps, 5 seeds, fair device comparison) needs GPU when charging.

## Encountered obstacles, root-cause diagnoses, applied fixes

| Obstacle | Root cause | Fix applied |
|----------|-----------|-------------|
| Agent treated first feasibility milestone as "goal reached" | No persistent experiment queue | Created `RESEARCH_QUEUE_2026-12-05.md` |
| MLA 3-seed run produced invalid wide CI | Only 2 distinct seeds | Replicated with 5 distinct seeds |
| Decode tok/s not comparable across arms | Prompt length + thermal state leaked | Wrote `benchmark_mixer_decode.py` |
| `train_run` always prefers CUDA | `get_device()` had no CPU override | Added `LAB_FORCE_CPU=1` env override |
| No agent state tracking across turns | Section 21.1 not implemented | Created `AGENT_STATUS_LOG.md` |
| Roadmap outdated (stopped at M-33) | Not updated after M-34..M-38 | Added M-39/M-40/M-41, candidates M-42/M-43/M-44 |
| No BPE tokenizer available | `tokenizers`/`tiktoken`/`transformers` not installed; no new deps | Wrote pure-Python `lab/data/bpe.py` |
| `--cpu` flag didn't force CPU | `--cpu` set config device=cpu but `train_run` uses `get_device()` which checks `LAB_FORCE_CPU` env var, not config; MLA ran on GPU despite --cpu | `--cpu` now sets `LAB_FORCE_CPU=1` so `get_device()` returns CPU |

## Open items / next actions

1. **R-1c-lite complete** — recorded honestly (device inconsistency noted: MLA ran on GPU despite --cpu flag). Fix applied: `--cpu` now sets `LAB_FORCE_CPU=1`.
2. **Experiment ledger** — 4 new rows added to `experiments/registry.jsonl` (chain valid, 9 total rows): R-1 dense (promoted), R-1 MLA (promoted), R-1c-lite dense CPU (promoted), R-1c-lite MLA (inconclusive, device inconsistency).
3. **Run R-1c full:** dense vs MLA at 2,000 steps, 5 seeds, fair device comparison, on GPU when charging.
4. **Characterize MLA seed variance** (std 0.1456) before promoting MLA to canonical default.
5. **R-2:** Run tokenizer comparison (char vs BPE) — needs GPU for meaningful results; script ready, BPE tokenizer implemented.
6. **Update roadmap** after every milestone (Section 20).

