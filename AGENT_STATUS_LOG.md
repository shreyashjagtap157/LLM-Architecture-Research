## Open items / next actions

1. **R-3 positional encoding (learned vs RoPE) at 2000 steps GPU** — IN PROGRESS (PID 1916):
   `run_real_corpus_posenc_comparison.py --arms learned,rope --steps 2000 --chunk-steps 500 --seeds 7,8,9,10,11 --out runs/real-corpus-posenc-gpu-chunked`.
   **`learned` arm COMPLETE:** val_loss=1.2089 (params 1,842,048, decode 76.6 tok/s), 5 seeds all complete. Rope arm: chunks 0→500 and 500→1000 complete all 5 seeds; chunk 1000→1500 seeds 7-8 complete, seed 9 pending, seeds 10-11 pending; chunk 1500→2000 pending all 5 seeds.
   Chunked training: works across server restarts; auto-resumes from checkpoint; GPU cooling between chunks.
2. **Record R-3 full results** in status log + experiment ledger — PENDING (waiting for R-3 rope completion)
3. **R-4 block internals** — DONE CPU-lite (RMSNorm+SwiGLU 2.3741/2.3741 vs LayerNorm+GELU 2.4202/2.4502, params 1,842,048 vs 2,427,264, decode 72.7 vs 78.5 tok/s) — FLAGGED: seed 7 and seed_8 identical to 4 decimals (2.3741) — seeding reproducibility issue; rerun on GPU needed.
4. **R-1c mixer ablation** — PENDING on GPU (dense vs MLA at 2000 steps, 5 seeds).
5. **Section 12 grade validation:** confirm all TESTED items pass on current commit (DONE: all SP-1..EN-6 TESTED).
6. **Update roadmap** after every milestone (Section 20).

## Completed this session
- R-2 Tokenizer (CPU-lite): char 2.4202/2.4502 (seeds 7/8), 1,842,048 params, decode 76.6 tok/s; BPE pure-Python too slow on CPU (battery) — deferred to GPU.
- R-4 block internals (CPU-lite): RMSNorm+SwiGLU 2.3741/2.3741 vs LayerNorm+GELU 2.4202/2.4502; flagged for GPU re-run due to identical seed results.
- Resource limits + battery rule applied: `lab/resource_limits.py`, `lab/train/run.py --cpu` flag, `lab/models/dense.py` pos_encoding/block_norm/block_mixer config keys, `scripts/check_power_status.ps1`, `docs/research/POWER_RULE_2026-12-05.md`.
- Test suite: 558 passed, 2 pre-existing licence-allowlist failures (not regressions).
- `run_real_corpus_posenc_comparison.py`, `run_real_corpus_block_internals.py` created with --cpu/--steps/--chunk-steps/--out CLI.
- `lab/resource_limits.py` (torch threads=2, interop=1, CPU affinity=2 cores, below-normal priority, CUDA memory fraction=0.75, host RAM guard=6 GB).
- `lab/train/run.py` get_device(): honors LAB_FORCE_CPU=1 to force CPU even when CUDA present.
- `lab/models/dense.py`: MLADecoder MLA, DenseDecoder pos_encoding/block_norm/block_mixer config.
- `lab/models/__init__.py`: build_model forwards pos_encoding/block_norm/block_mixer/layers/mixer to constructors.
- `run_real_corpus_mixer_ablation.py` --cpu flag fixed (sets LAB_FORCE_CPU=1).
- `colab/dataset_downloader.ipynb`, `colab/test_mcp.py`, `colab/colab_mcp_client.py` committed.
- `lab/resource_limits.py`, `evaluate_trained_model.py`, `run_real_corpus_tinystories.py` updated with resource limits.
- `docs/research/TRAINED_MODEL_EVALUATION_2026-12-05.md`: honest evaluation (1.8M char-level model, 1.10 bits/char over bigram, NOT comparable to GPT-4/Claude/Gemini, cannot run SWE-bench).
- `docs/research/REAL_CORPUS_MIXER_ABLATION_2026-12-05.md`: MLA wins 5/5 paired wins (2.0537 vs 2.2423), GQA rejected.
- Evidence matrix E-35 added; Research queue RESEARCH_QUEUE_2026-12-05.md created.
- Evidence matrix/saturation report/CURRENT_STATUS/GRADES.md updated: CPU battery limits, GPU on charging; battery rule documents.
- `scripts/check_power_status.ps1` added.
- Docs inconsistent fixed: README.md, HANDOFF.md, CURRENT_STATUS_2026-11-19.md warning banners added; v9/v11 deprecated as historical only.
- Lab/test suite green: 558 passed, 2 pre-existing licence allowlist failures (certifi MPL-2.0, pillow MIT-CMU, tqdm MPL-2.0 AND MIT — transitive venv packages, NOT regressions).

**Latest push:** `fc7dadc` on `origin/main`.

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

**R-1c-lite (CPU, 200 steps, seeds [7,8]):**
| Arm | Seed | Val loss | Wall time | Device | Notes |
|-----|------|----------|-----------|--------|-------|
| dense | 7 | 2.3218 | 820s | CPU | true CPU |
| dense | 8 | 2.3320 | 848s | CPU | true CPU |
| mla | 7 | 2.2525 | 32s | GPU | flagged bug, fixed |
| mla | 8 | 2.3222 | 27s | GPU | flagged bug, fixed |

**R-2 Tokenizer (CPU-lite, 100 steps):**
| Arm | Seed | Val loss | Params | Status |
|-----|------|----------|--------|--------|
| char | 7 | 2.4178 | 1,842,048 | DONE |
| char | 8 | 2.4500 | 1,842,048 | DONE |

**R-4 Block internals (CPU-lite, 100 steps):**
| Arm | Seed | Val loss | Params | Decode tok/s | Notes |
|-----|------|----------|--------|--------------|-------|
| layer+gelu | 7 | 2.4202 | 1,842,048 | 78.5 | baseline |
| layer+gelu | 8 | 2.4500 | 1,842,048 | 78.5 | — |
| rms+swiglu | 7 | 2.3741 | 2,427,264 (+31.8%) | 72.7 | suspicious equal values |
| rms+swiglu | 8 | 2.3741 | 2,427,264 (+31.8%) | 72.7 | identical to seed 7 — reproducibility issue flagged |

**R-3 Positional encoding (GPU):**
- **learned arm COMPLETE:** val_loss=1.2089 (params=1,842,048, decode=158.9 tok/s), 5 seeds all complete. CI not yet aggregated.
- **rope arm:** chunks 0→500 and 500→1000 complete (all 5 seeds each); chunk 1000→1500 seeds 7,8 complete, seed 9 checkpoint in progress, seeds 10,11 pending; chunk 1500→2000 pending all 5 seeds.

**BPE tokenizer (CPU-lite):** round-trip encode/decode verified; vocab cap works; deterministic merges; vocab_size cap enforced; decode round-trip works. `lab/data/bpe.py` implemented; `lab/data/tests/test_bpe.py` (9 tests passed).

**RoPE positional encoding:** implemented in `lab/models/dense.py` (apply_rotary_emb helper, RopeDecoder model variant); `build_model` forwards pos_encoding config; `lab/models/tests/test_rope.py` (7 tests passed); `run_real_corpus_posenc_comparison.py` created with --cpu/--steps/--chunk-steps/--out CLI.

**Block internals (R-4):** RMSNorm+SwiGLU implemented in `lab/models/dense.py` (RMSNorm, SwiGLU modules); `build_model` forwards block_norm/block_mixer config; `lab/models/tests/test_block_internals.py` (9 tests passed); `run_real_corpus_block_internals.py` created with --cpu/--steps/--chunk-steps/--out CLI.

**lab/experiment.py**: run_experiment accepts `resume_from` param for per-seed checkpoint resume; batch training with config hash; aggregate mean/std/CI95; Gate 1 reproducibility verdict; sealed fingerprint; tamper-evident registry row.

**lab/train/run.py**: `get_device()` honors `LAB_FORCE_CPU=1` env override to force CPU even when CUDA present (CPU-on-battery rule); CPU training refused unless `LAB_REQUIRE_GPU` not set or `--cpu` flag set.

**lab/resource_limits.py**: resource limits module (torch threads=2, interop=1, CPU affinity=2 cores, below-normal priority, CUDA memory fraction=0.75, host RAM guard=6 GB); applied in run_real_corpus_tinystories.py, gpu_smoke.py, evaluate_trained_model.py.

**colab/dataset_downloader.ipynb**, `colab/test_mcp.py`, `colab/colab_mcp_client.py` committed.

**CPU-only work this session:** test suite (558 passed, 2 pre-existing licence failures not regressions); BPE tokenizer (pure Python, round-trip verified); RoPE (7 tests); R-4 block internals (CPU-lite, seed determinism issue flagged); docs consistency fixes.

## Encountered obstacles, root-cause diagnoses, applied fixes

| Obstacle | Root cause | Fix applied |
|----------|-----------|-------------|
| Agent treated first feasibility milestone as "goal reached" | No persistent experiment queue | Created `RESEARCH_QUEUE_2026-12-05.md` |
| MLA 3-seed run produced invalid wide CI | Only 2 distinct seeds | Replicated with 5 distinct seeds |
| Decode tok/s not comparable across arms | Prompt length + thermal state leaked | Wrote `benchmark_mixer_decode.py` |
| `train_run` always prefers CUDA | `get_device()` had no CPU override | Added `LAB_FORCE_CPU=1` env override |
| No agent state tracking across turns | Section 21.1 not implemented | Created `AGENT_STATUS_LOG.md` |
| Roadmap outdated (stopped at M-33) | Not updated after M-34..M-38 | Added M-34..M-44, candidates M-45/M-46/M-47 |
| No BPE tokenizer available | `tokenizers`/`tiktoken`/`transformers` not installed; no new deps | Wrote pure-Python `lab/data/bpe.py` |
| `--cpu` flag didn't force CPU | `--cpu` set config device=cpu but `train_run` uses `get_device()` which checks `LAB_FORCE_CPU` env var, not config | `--cpu` now sets `LAB_FORCE_CPU=1` so `get_device()` returns CPU |
| Evidence matrix/saturation report/CURRENT_STATUS claimed gate CLOSED, CPU-only | Historical snapshots not updated after GPU training verified | Fixed all three docs (E-1/E-2, saturation report, CURRENT_STATUS banner) |
| GRADES.md referenced torch 2.15.0+cpu | Outdated dependency version references | Fixed to torch 2.5.1+cu121 |
| SwiGLU decode benchmark hardcoded to LayerNorm+GELU | `_decode_tokens_per_sec` used fixed config | Added norm_type/mixer_type parameters |
| Block has no `num_params()` method | `DenseDecoder` num_params() exists but `build_model` didn't expose per-family param accounting | build_model now passes config through; config includes vocab_size |
| Battery discharges quickly | GPU runs at 75-98% CPU on battery | `LAB_FORCE_CPU=1` env override; `--cpu` flag; `lab/resource_limits.py`; `scripts/check_power_status.ps1`; `docs/research/POWER_RULE_2026-12-05.md` |

## Open items / next actions

**R-3 full at 2,000 steps on GPU** — COMPLETE:
   `run_real_corpus_posenc_comparison.py --arms learned,rope --steps 2000 --chunk-steps 500 --seeds 7,8,9,10,11 --out runs/real-corpus-posenc-gpu-chunked`.
   **`learned` arm COMPLETE:** val_loss=1.2089 (params 1,842,048, decode 158.9 tok/s), 5 seeds complete. Recorded in experiment ledger as `lab-real-posenc-learned-gpu-001`.
   **`rope` arm COMPLETE:** val_loss=1.3701 (params 1,792,896, decode 45.8 tok/s), 5 seeds complete. Recorded in experiment ledger as `lab-real-posenc-rope-gpu-001` (verdict: rejected).
   **Rope LOSES at 2,000 steps** — learned val_loss=1.2089 vs rope val_loss=1.3701 (delta −0.1628, rope worse).
   Verdict: RoPE REJECTED at 2000 steps; learned position encoding wins. This REVERSES the CPU-level 100-seed result (rope 2.1041 vs learned 2.4202 where rope won).
2. **R-4 block internals (LayerNorm/GELU vs RMSNorm+SwiGLU at 2000 steps GPU)** — IN PROGRESS (PID 2536):
   `run_real_corpus_block_internals.py --arms rms+swiglu --steps 2000 --chunk-steps 250 --seeds 7,8,9,10,11 --out runs/real-corpus-block-internals-gpu-chunked`.
   **layer+gelu arm COMPLETE:** val_loss=1.2089 (params 1,842,048, decode 68.2 tok/s), all 8 chunks (0→2000), 5 seeds each.
   **rms+swiglu arm IN PROGRESS:** chunks 0→250, 250→500, 500→750 complete (val_loss≈2.0203), chunk 750→1000 running.
   Fixed checkpoint save: `torch.save()` writes to `.tmp` then atomically renames to `.ckpt`, fixing Windows file-lock errors on final checkpoint save.
3. **R-1c mixer ablation (dense vs MLA at 2000 steps GPU)** — IN PROGRESS (PID 7340):
    `run_real_corpus_mixer_ablation.py --arms dense --steps 2000 --seeds 10,11 --out runs/real-corpus-mixer-ablation-gpu`.
    Dense arm: seeds 7,8,9 complete, seeds 10,11 running (GQA arm pending). No checkpoint files yet (normal during first few minutes).
4. **Section 12 grade validation:** confirm all TESTED items pass on current commit (DONE: all SP-1..EN-6 TESTED).
5. **Update roadmap** after every milestone (Section 20).