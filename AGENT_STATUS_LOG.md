# Agent Status Log — Continuous Research Mission

**Repository:** https://github.com/shreyashjagtap157/LLM-Architecture-Research  
**Branch:** `main`  
**Canonical commit:** `9260691` (pushed to origin/main)  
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

**Latest push:** `9260691` on `origin/main`.

---

## Verified outputs

**Mixer ablation (R-1), 5 distinct seeds [7,8,9,10,11], 400 steps, GPU:**

| Arm | Params | Val loss mean | Std | CI95 | KV bytes/position | Decode tok/s (fair benchmark) |
|-----|--------|---------------|-----|------|-------------------|-------------------------------|
| dense | 1,842,048 | 2.2423 | 0.0149 | [2.2292, 2.2553] | 1536 | 52.2 |
| mla | 1,766,784 | **2.0537** | 0.1456 | [1.9260, 2.1813] | **384** | **48.5** |
| gqa | 1,594,752 | 2.2588 | ~0 | [2.2588, 2.2588] | 256 | 50.3 |

- MLA beat dense on 5/5 paired seeds (paired delta −0.1886, sign test p = 0.031).
- MLA uses 4× smaller KV cache (384 vs 1536 bytes/position) and 75,264 fewer params.
- MLA seed variance is high (std 0.1456 vs 0.0149) — cause not yet established; leading hypothesis: initialization sensitivity.
- Fair decode benchmark: all arms within noise (44–64 tok/s); earlier arm-end tok/s discarded as measurement artifact.

**Verdict (R-1):** MLA = KEEP as candidate preferred mixer; GQA = REJECT for this config (worse than dense, speed within noise); dense = control.

**Screening run (R-1c-lite, CPU, 200 steps, seeds [7,8,7]):** IN PROGRESS — reached `=== dense ===`, not yet complete. Background job PID 5824.

---

## Encountered obstacles, root-cause diagnoses, applied fixes

| Obstacle | Root cause | Fix applied |
|----------|-----------|-------------|
| Agent treated first feasibility milestone as "goal reached" | No persistent experiment queue; goal continuity not machine-actionable | Created `RESEARCH_QUEUE_2026-12-05.md` with R-0..R-10 |
| MLA 3-seed run produced invalid wide CI (repeated seed 7) | Only 2 distinct seeds; repeated sample isn't independent | Replicated with 5 distinct seeds [7,8,9,10,11] |
| Decode tok/s numbers not comparable across arms | Measured once per arm after training; prompt length + thermal state leaked | Wrote `benchmark_mixer_decode.py`: fixed 64-token prompt, 3 alternating rounds, batch 1 & 8 |
| `train_run` always prefers CUDA when available | `get_device()` had no CPU override | Added `LAB_FORCE_CPU=1` env override in `lab/train/run.py` |
| No agent state tracking across turns | Section 21.1 of Master Goal not yet implemented | Creating `AGENT_STATUS_LOG.md` now |

---

## Open items / next actions

1. **Wait** for CPU background job (200 steps) to finish; record result here. (Still on dense arm — CPU is slow.)
2. **Run R-1c full:** dense vs MLA at 2,000 steps, 5 seeds, on GPU when charging.
3. **Characterize MLA seed variance** (std 0.1456) before promoting MLA to canonical default.
4. **R-2:** Tokenizer comparison — character-level vs BPE at matched parameter budget. BPE tokenizer not yet implemented; no `tokenizers`/`tiktoken`/`transformers` installed; will write pure-Python BPE in `lab/data/bpe.py`.
5. **Run test suite** as validation gate (Section 21.2) before committing further changes. (DONE: 533 passed, 2 pre-existing licence failures.)
6. **Update roadmap** `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` after every milestone (Section 20).

---

## Resource & environment notes

- Machine: RTX 3050 Laptop GPU, 4 GB VRAM; host RAM budget 512 MB for data; 2 logical CPU cores max.
- Battery: discharging (`BatteryStatus=1`, 100% charge) → CPU-only this session.
- Python: `.venv\Scripts\python.exe` (repository-local venv).
- `.venv/` is gitignored and not committed.
- Dataset-rights gate: open only for roneneldan/TinyStories rev `f54c09fd` (CDLA-Sharing-1.0).
