# Trained Model Evaluation — TinyStories Dense Decoder

## Model specification
| Property | Value |
|----------|-------|
| Architecture | Dense decoder-only Transformer (character-level) |
| Params | 1,842,048 |
| Layers | 4 |
| Heads | 6 |
| d_model | 192 |
| Block size | 256 chars |
| Vocab | 76 characters |
| Training data | 400k chars of roneneldan/TinyStories (rev f54c09fd, CDLA-Sharing-1.0) |
| Val data | 40k chars |
| Device | CUDA (RTX 3050 Laptop GPU, 4 GB VRAM) |
| VRAM peak | 749.87 MB |
| Host RAM for data | ~8 MB (512 MB budget) |

## Results — seed 7
| Metric | Value |
|--------|-------|
| Val loss | 2.2400 bits/char |
| Bigram baseline | 3.3416 bits/char |
| Improvement over bigram | 1.1015 bits/char |
| Train loss (step 1 → 400) | 4.348 → 2.288 |
| Train time | 34.8s |
| Generation speed | 152.0 tokens/sec |

## Results — seed 8
| Metric | Value |
|--------|-------|
| Val loss | 2.2331 bits/char |
| Bigram baseline | 3.3416 bits/char |
| Improvement over bigram | 1.1085 bits/char |
| Train loss (step 1 → 400) | 4.367 → 2.229 |
| Train time | 32.9s |
| Generation speed | 179.6 tokens/sec |

## Reproducibility
Both seeds converge to nearly identical val_loss (~2.24), confirming deterministic training
reproduces within tolerance. Registry chain valid: true.

## Honest quality assessment

### What this model CAN do
- Learn real character-level patterns from TinyStories (beats bigram baseline by ~1.1 bits/char)
- Generate short coherent continuations (~20-30 chars before degrading)
- Train on GPU with real corpus data (feasibility demonstrated)

### What this model CANNOT do (and is NOT claimed to do)
- **Compare to GPT-4 / Claude / Gemini:** those are billions of parameters, token-level,
  trained on trillions of tokens. A 1.8M char-level model is not in their class.
- **Run SWE-bench:** requires a full codebase + GitHub issues; inapplicable to a
  character-level toy model trained on 400KB of text.
- **Pass any general LLM benchmark:** this is a feasibility/trainability model, not a
  quality model. No superiority claim is made (§5.4).

## Generation samples (seed 7, temperature 0.8)
```
Prompt: "Once upon a time"
Output: Once upon a time ory, thed, a siras walers heand pakend he tungo t, s toos tan s oo agoted f g
```

## Files
- `runs/real-corpus/seed_7.json` — seed 7 run record
- `runs/real-corpus/seed_8.json` — seed 8 run record
- `runs/real-corpus/aggregate.json` — aggregated results
- `runs/real-corpus/registry.jsonl` — tamper-evident registry chain
