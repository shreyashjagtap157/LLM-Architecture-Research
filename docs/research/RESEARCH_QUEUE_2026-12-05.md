# Research queue — continuous architecture loop

**Created:** 2026-12-05
**Purpose:** the goal is continuous. This file is the persistent "what next" ledger so a
finished milestone is never mistaken for a finished programme. One experiment runs at a
time; every result is recorded as keep, reject, or inconclusive with the reason.

## Status

| ID | Experiment | Status | Result |
|----|------------|--------|--------|
| R-0 | Dense decoder on TinyStories (GPU feasibility) | DONE | val_loss 2.240 / 2.233 (seeds 7/8); 1.84M params; 152–180 tok/s |
| R-1 | Real-corpus mixer ablation: dense vs GQA vs MLA, matched dims, 3 + 5 seeds | DONE | MLA 5/5 paired wins (2.054 vs 2.242), 4× KV; GQA rejected for this config |
| R-1c | Longer-horizon dense vs MLA, 2,000 steps, 5 seeds | IN_PROGRESS (CPU) | --cpu run at 200 steps seeds [7,8,7] started on battery; then 2,000 steps on GPU when charging |
| R-2 | Tokenizer: character-level vs BPE at matched parameter budget | QUEUED | — |
| R-3 | Positional encoding: learned vs RoPE, TinyStories, matched budget | QUEUED | — |
| R-4 | Block internals: LayerNorm+GELU vs RMSNorm+SwiGLU, matched params | QUEUED | — |
| R-5 | MoE FFN vs dense FFN at matched active parameters | QUEUED | — |
| R-6 | Hybrid/linear-attention layers on real corpus vs dense control | QUEUED | — |
| R-7 | Context length 256 vs 512 vs 1024 at matched tokens seen | QUEUED | — |
| R-8 | INT8 KV/weight quantization: quality loss vs decode speed/memory | QUEUED | — |
| R-9 | SFT/DPO on TinyStories-style instruction pairs vs base model | QUEUED | — |
| R-10 | Safety canaries against the trained SLM (injection/poisoning) | QUEUED | — |

## Acceptance rules

- Same corpus revision, tokenizer, step/token budget, and seed set for every arm.
- Report mean, std, CI95 over seeds; a repeated seed for the reproducibility check.
- Report parameter count, KV bytes per position, decode tokens/sec, peak VRAM, peak temp.
- Keep an implementation only if it is no worse on val_loss within CI **and** wins on the
  property it targets (memory, speed, or quality). Otherwise record a negative result.
- No "state of the art" claim without an independent matched baseline. Frontier-model
  comparisons only where the same benchmark is applicable at this model scale; a 1.8M
  character-level model is not compared to GPT-4/Claude/Gemini on SWE-bench.

## Known gaps that block or limit the loop

- Colab MCP bearer token not yet available: no remote GPU, no Drive dataset inventory.
- Local GPU is 4 GB VRAM / ~80 °C cap: model sizes and step counts are bounded.
- Dataset-rights gate is open only for roneneldan/TinyStories rev `f54c09fd`.
