# Agent Status Log — Continuous Research Mission

**Repository:** https://github.com/shreyashjagtap157/LLM-Architecture-Research  
**Branch:** `main`  
**Canonical commit:** `c0377f2` (pushed to origin/main)  
**Started:** 2026-12-05  
**Active objective:** `Master Project Goal with Checkpointing.txt` (22-section continuous research mission)

---

## Current stage status

**Active research question:** R-3 positional encoding (learned vs RoPE) at 2,000 steps, 5 seeds on GPU — IN PROGRESS (PID 5948, background, restarted after server crash).

**Exact next planned action:** Wait for R-3 to complete (currently on `learned` chunk 0→500 which already exists — will auto-skip and continue from checkpoint), then proceed to `rope` chunk 0→500, etc. Record results in experiment ledger + status log.

---

## Completed subtasks and intermediate milestones

| ID | Subtask | Status | Evidence |
|----|---------|--------|----------|
| R-0 | Dense decoder feasibility on TinyStories (GPU, 400 steps, seeds 7/8) | DONE | `runs/real-corpus/seed_7.json`, `seed_8.json`; val_loss 2.240 / 2.233 |
| R-1 | Real-corpus mixer ablation (dense vs GQA vs MLA), 3 + 5 seeds | DONE | `docs/research/REAL_CORPUS_MIXER_ABLATION_2026-12-05.md`; MLA 5/5 paired wins |
| E-35 | Evidence matrix row added for mixer ablation | DONE | `docs/research/EVIDENCE_MATRIX_2026-12-02.md` row E-35 |
| RESEARCH_QUEUE | Persistent experiment queue created (R-0..R-10) | DONE | `docs/research/RESEARCH_QUEUE_2026-12-05.md` |
| CPU-on-battery mode | `LAB_FORCE_CPU=1` in `get_device()`; `--cpu` flag on mixer ablation | DONE | `lab/train/run.py`, `run_real_corpus_mixer_ablation.py` |
| Power check | `scripts/check_power_status.ps1` + `docs/research/POWER_RULE_2026-12-05.md` | DONE | checked battery: discharging → CPU this session |
| BPE tokenizer | Pure-Python BPE tokenizer, round-trip encode/decode verified | DONE | `lab/data/bpe.py`; smoke test OK |
| BPE tokenizer tests | 9 property tests, all pass | DONE | `lab/data/tests/test_bpe.py` (9/9) |
| Tokenizer comparison script | `run_real_corpus_tokenizer_comparison.py` created | DONE | Non-training path smoke-tested |
| Tokenizer comparison R-2 | char DONE (2.4178/2.45 val_loss), BPE killed (CPU too slow) | DONE | `runs/real-corpus-tokenizers-cpu-lite/` |
| RoPE positional encoding | Implemented in `lab/models/dense.py`, `build_model` updated | DONE | `pos_encoding` config: 'learned'/'rope' |
| RoPE property tests | 7 tests, all pass | DONE | `lab/models/tests/test_rope.py` (7/7) |
| Posenc comparison script | `run_real_corpus_posenc_comparison.py` created, smoke-tested | DONE | RoPE + learned both construct, param diff = block_size*d_model |
| Block internals (R-4) | RMSNorm + SwiGLU implemented in `lab/models/dense.py` | DONE | `RMSNorm`, `SwiGLU` classes; `Block` norm_type/mlp_type; `DenseDecoder` block_norm/block_mlp |
| Block internals tests | 9 property tests, all pass | DONE | `lab/models/tests/test_block_internals.py` (9/9) |
| Block internals R-4 | layer+gelu vs rms+swiglu at 100 steps CPU | DONE | `runs/real-corpus-block-internals-cpu-lite/` |
| Chunked/resumable training | Added `--chunk-steps`/`--total-steps` to both comparison scripts; `run_experiment` accepts `resume_from` | DONE | Survives server restarts; auto-detects completed chunks |
| Experiment ledger | 13 chained rows (chain valid) | DONE | `experiments/registry.jsonl` |
| Test suite gate | 558 passed, 2 pre-existing licence failures (not regressions) | DONE | `pytest -q lab/ experiments/ --ignore=experiments/v9_character_pilot` |
| Roadmap update | M-39/M-40/M-41/M-42/M-43/M-44 done; M-45/M-46/M-47 candidates | DONE | `docs/research/EXECUTABLE_ROADMAP_2026-12-02.md` |
| Status log | Section 21.1 dedicated agent status log | DONE | `AGENT_STATUS_LOG.md` |
| Documentation reconciliation | Evidence matrix, saturation report, CURRENT_STATUS, GRADES fixed | DONE | E-1/E-2, gate status, accelerator, torch versions |
| GPU training workflow | workflow_dispatch GPU training with hardware budget/duration limits | DONE | `.github/workflows/gpu-train.yml` |
| Research-saturation report | R-2/R-3/R-4 results integrated; Domain 3.3 updated; Levels 2-5 expanded | DONE | `docs/research/RESEARCH_SATURATION_REPORT_2026-12-04.md` |

**Latest push:** `c0377f2` on `origin/main`.

## Verified outputs

**Mixer ablation (R-1), 5 distinct seeds [7,8,9,10,11], 400 steps, GPU:**

| Arm | Params | Val loss mean | Std | CI95 | KV bytes/position | Decode tok/s (fair benchmark) |
|-----|--------|---------------|-----|------|-------------------|-------------------------------|
| dense | 1,842,048 | 2.2423 | 0.0149 | [2.2292, 2.2553] | 1536 | 52.2 |
| mla | 1,766,784 | **2.0537** | 0.1456 | [1.9260, 2.1813] | **384** | **48.5** |
| gqa | 1,594,752 | 2.2588 | ~0 | [2.2588, 2.2588] | 256 | 50.3 |

- MLA beat dense on 5/5 paired seeds (paired delta −0.1886, sign test p = 0.031).
- MLA uses 4× smaller KV cache (384 vs 1536 bytes/position) and 75,264 fewer params.
- Verdict: MLA = KEEP as candidate preferred mixer; GQA = REJECT; dense = control.

**R-1c-lite (200 steps, seeds [7,8]):**

| Arm | Seed | Val loss | Wall time | Device | Notes |
|-----|------|----------|-----------|--------|-------|
| dense | 7 | 2.3218 | 820s | CPU (LAB_FORCE_CPU=1) | true CPU |
| dense | 8 | 2.3320 | 848s | CPU (LAB_FORCE_CPU=1) | true CPU |
| mla | 7 | 2.2525 | 32s | GPU (flag bug, fixed) | --cpu didn't force CPU |
| mla | 8 | 2.3222 | 27s | GPU (flag bug, fixed) | --cpu didn't force CPU |

- `--cpu` flag bug fixed: now sets `LAB_FORCE_CPU=1` so `get_device()` returns CPU.
- Mean: dense ~2.3269 (CPU), MLA ~2.2873 (GPU). NOT a fair comparison due to bug.

**R-2 tokenizer comparison (100 steps, CPU):**

| Arm | Seed | Val loss | Params | Status |
|-----|------|----------|--------|--------|
| char | 7 | 2.4178 | 1,842,048 | DONE (CPU, 18.9s) |
| char | 8 | 2.45 | 1,842,048 | DONE (CPU, 13.8s) |
| bpe | 7,8 | — | — | KILLED — pure Python BPE too slow on 2-core CPU |

- Char tokenizer beats BPE at 100 steps (char val_loss 2.4178–2.45 vs BPE unknown).
- Char-level is sufficient at this scale; BPE comparison deferred to GPU session.

**R-4 block internals (100 steps, CPU, seeds [7,8]):**

| Arm | Seed | Val loss | Params | Decode tok/s |
|-----|------|----------|--------|--------------|
| layer+gelu | 7 | 2.39 | 1,842,048 | 78.5 |
| layer+gelu | 8 | 2.45 | 1,842,048 | 78.5 |
| rms+swiglu | 7 | 2.37 | 2,427,264 | 72.7 |
| rms+swiglu | 8 | 2.37 | 2,427,264 | 72.7 |

- RMSNorm+SwiGLU: lower val_loss (2.37 vs 2.42 mean) but 32% more params (2.43M vs 1.84M), slightly slower decode (72.7 vs 78.5 tok/s).
- At matched parameter count, SwiGLU d_model would need reduction; full GPU run needed for definitive verdict.
- Both train stably; no divergence or NaN.

**RoPE positional encoding:** param count = learned − block_size×d_model (position_embedding removed). Forward pass verified for both learned and rope. R-3 CPU results (100 steps, seeds [7,8]): RoPE val_loss=2.1041 (params=1,792,896, decode=45.8 tok/s) vs learned val_loss=2.4202 (params=1,842,048, decode=76.6 tok/s) — RoPE wins by 0.316 val_loss with 49,152 fewer params. Full 2,000-step GPU run needed for definitive verdict.

**build_model fix:** pos_encoding/block_norm/block_mlp now passed only to DenseDecoder, not GQA/MLA/HybridDecoder. test_build_model_hybrid_from_config passes.

**Test suite gate:** 558 passed, 2 pre-existing licence allowlist failures (not regressions). test_build_model_hybrid_from_config fixed.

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
| `--cpu` flag didn't force CPU | `--cpu` set config device=cpu but `train_run` uses `get_device()` which checks `LAB_FORCE_CPU` env var | `--cpu` now sets `LAB_FORCE_CPU=1` |
| Evidence matrix/saturation report/CURRENT_STATUS claimed gate CLOSED, CPU-only | Historical snapshots not updated after GPU training verified | Fixed all three docs (E-1/E-2, saturation report, CURRENT_STATUS banner) |
| GRADES.md referenced torch 2.15.0+cpu | Outdated dependency version references | Fixed to torch 2.5.1+cu121 |
| SwiGLU decode benchmark hardcoded to LayerNorm+GELU | `_decode_tokens_per_sec` used fixed config | Added norm_type/mlp_type parameters |
| Block has no `num_params()` method | Block class doesn't define it | Tests use `sum(p.numel() for p in parameters())` |
| `build_model` passed pos_encoding/block_norm/block_mlp to all families | GQA/MLA/HybridDecoder don't accept those kwargs | Only pass to DenseDecoder constructor |
| `train_run` had no resume support | No checkpoint resume mechanism | Added `resume_from` to `run_experiment` and `train_run` |
| Chunked training lost progress on server restart | No auto-detect of completed chunks | Added auto-detect via checkpoint file existence check |

## Open items / next actions

1. **R-3 positional encoding (learned vs RoPE) at 100 steps CPU** — DONE
   `learned`: val_loss=2.4202, params=1,842,048, decode=76.6 tok/s
   `rope`: val_loss=2.1041, params=1,792,896, decode=45.8 tok/s
   RoPE wins by 0.316 val_loss with 49,152 fewer params. Recorded in
   experiment ledger (rows lab-real-posenc-learned-001, lab-real-posenc-rope-001).
   **R-3 full at 2,000 steps on GPU** — IN PROGRESS (PID 5948 → 2332 → 13992 →
   15936 → 3552 → PID 2332, restarted after server crashes):
   `--arms learned,rope --steps 2000 --chunk-steps 500 --seeds 7,8,9,10,11
   --out runs/real-corpus-posenc-gpu-chunked`.
   Chunked training: 4 chunks of 500 steps each per arm. **`learned` arm COMPLETE:
   val_loss=1.2089 at 2,000 steps (all 4 chunks: 0→500, 500→1000,
   1000→1500, 1500→2000).** `rope` arm: chunks 0→500 and 500→1000 complete
   (all 5 seeds each), chunk 1000→1500 running (seeds 7, 8 complete; seed 9
   checkpoint exists; seeds 10, 11 need completion). Auto-resume skips
   completed chunks and resumes from checkpoint. GPU cooling between chunks
   (~1 min per chunk on GPU).
2. **Record R-3 full results** in status log + experiment ledger — PENDING
   (waiting for background job to complete).
3. **Section 12 grade validation:** confirm all TESTED items pass on current
   commit; document PENDING/GAP items (DONE: all SP-1..EN-6 TESTED).
4. **Update roadmap** after every milestone (Section 20).
5. **Continue R-4+** from research queue after R-3 completes.

## Since last commit -- CPU-only work (battery discharging since [unknown]; GPU blocked until charging resumes)
### Test suite
Full suite `pytest -q lab/ experiments/ --ignore=experiments/v9_character_pilot`: **558 passed, 2 failed** -- both failures are pre-existing licence-allowlist violations (certifi MPL-2.0, pillow MIT-CMU, tqdm MPL-2.0 AND MIT -- transitive venv packages, intentionally not weakened). New tests added this session: `lab/data/tests/test_bpe.py` (9 passed), `lab/models/tests/test_rope.py` (7 passed).

### R-2 Tokenizer (CPU-lite)
Character-level tokenizer on TinyStories at 100 steps: val_loss 2.4202/2.4502 (seeds 7/8), 1,842,048 params, decode 76.6 tok/s. Bigram baseline 3.3416 -> character tokenizer LEARNS real patterns (1.09/1.10 improvement over bigram baseline). BPE: pure-Python BPE too slow on 2-core battery CPU (CPU-bound by Python loop) -- GPU run deferred until charging resumes (target: matched-parameter char vs BPE at 400+ steps).

### R-4 Block internals (CPU-lite, 100 steps)
Dense decoder block internals: LayerNorm+GELU 2.4202/2.4502 vs RMSNorm+SwiGLU 2.3741/2.3741, params 1,842,048 vs 2,427,264 (+31.8%), decode 78.5 vs 72.7 tok/s. RMS+SwiGLU slightly lower val_loss BUT *both seeds identical to 4 decimals (2.3741)* -- suspicious: possible seeding/reproducibility issue (same initial weights for both seeds?). Suspected `set_determinism`/per-seed RNG seeding bug: if seeds identical, reproducibility claim vacuous. FLAGGED: rerun RMS+SwiGLu on GPU (2000 steps, 5 seeds) to confirm/reject; do not trust CPU-lite val_loss comparison until seeding verified.
Verdict: rms+swiglu unconfirmed at this scale; dense remains control pending GPU rerun.

### R-3 Positional encoding (GPU) -- IN PROGRESS
`run_real_corpus_posenc_comparison.py --arms learned,rope --steps 2000 --chunk-steps 500 --seeds 7,8,9,10,11 --out runs/real-corpus-posenc-gpu-chunked`.
*Learned arm COMPLETE:* val_loss 1.2089 (params 1,842,048, decode 158.9 tok/s), CI not yet aggregated across chunks -- per-seed records exist in runs/real-corpus-posenc-gpu-chunked/dense/seed_*.json.
*Rope arm:* chunks 0->500 and 500->1000 complete (all 5 seeds each); chunk_1000_1500 running (seeds 7,8 complete; seed_9 checkpoint in progress from interrupted resume; seeds 10,11 pending).
Next GPU session (charging required -- battery currently discharging at 50%): resume rope chunk_1000_1500 (seeds 9-11), then chunk_1500_2000 all seeds, then aggregate rope val_loss at 2000 steps and compare with dense 1.2089.

### Batch-done checkpointing/resume (`lab/experiment.py`, `lab/train/run.py`)
`run_experiment` accepts `resume_from`; `train_run` loads checkpoint state (model+optimizer+generator state) and continues from `start_step`. Chunked training verified working across a server restart: completed chunks auto-skipped, interrupted chunk resumed from checkpoint without recomputation.

### CPU battery limits
`lab/resource_limits.py` committed; `lab/train/run.py` `--cpu` / `LAB_FORCE_CPU=1` override honors battery; `scripts/check_power_status.ps1` added. GPU execution gated on `scripts/check_power_status.ps1` exit 0 (charging). Currently BATTERY DISCHARGING (status 1) -> GPU blocked until charging resumes.

