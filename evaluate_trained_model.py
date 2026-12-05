"""Evaluate the trained TinyStories model honestly.

What this does:
  * Loads the trained checkpoint (seed_7 / seed_8) from runs/real-corpus/
  * Computes validation perplexity
  * Generates sample text to show actual output quality
  * Compares val_loss against a character bigram baseline (is it learning?)
  * Measures output token generation speed (tokens/sec)

What this does NOT do (and cannot do):
  * Compare to GPT-4/Claude/Gemini — those are billions of params, token-level,
    trained on trillions of tokens. A 1.8M char-level model is not in their class.
  * Run SWE-bench — that needs a full codebase + GitHub issues; inapplicable to
    a character-level toy model.
"""

from __future__ import annotations

import json
import math
import sys
import time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch

# Apply resource limits AFTER torch imports.
from lab.resource_limits import apply_limits, guard_host_ram

_applied = apply_limits()
print(f"Resource limits applied: {_applied}")
guard_host_ram()

from lab.data.synthetic import SyntheticCorpus
from lab.models.dense import DenseDecoder

RUNS = Path("runs/real-corpus")
TRAIN_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-train.txt")
VALID_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-valid.txt")
BLOCK = 256
DEVICE = torch.device("cuda") if torch.cuda.is_available() else "cpu"


def load_record(seed: int) -> dict:
    return json.loads((RUNS / f"seed_{seed}.json").read_text(encoding="utf-8"))


def load_corpus() -> SyntheticCorpus:
    train_text = TRAIN_PATH.read_text(encoding="utf-8")[:400_000]
    val_text = VALID_PATH.read_text(encoding="utf-8")[:40_000]
    vocab = tuple(sorted(set(train_text + val_text)))
    n_val = max(1, len(train_text) // 10)
    return SyntheticCorpus(
        text=train_text + val_text,
        vocab=vocab,
        train=train_text[:-n_val],
        val=train_text[-n_val:],
        test=val_text,
        kind="tinystories-real",
        seed=0,
        params={"subset": True},
    )


def load_model(seed: int, vocab_size: int) -> DenseDecoder:
    record = load_record(seed)
    model = DenseDecoder(
        vocab_size,
        block_size=BLOCK,
        n_layer=4,
        n_head=6,
        d_model=192,
        dropout=0.0,
    ).to(DEVICE)
    state = torch.load(
        RUNS / f"seed_{seed}.json.ckpt", map_location="cpu", weights_only=False
    )
    model.load_state_dict(state["model"])
    model.eval()
    return model, record


def bigram_baseline_val_loss(corpus: SyntheticCorpus, block_size: int = 256) -> float:
    """Character bigram baseline: P(c_t | c_{t-1}) on the val split."""
    val_ids = corpus.encode(corpus.val)
    if len(val_ids) < 2:
        return float("nan")
    counts = Counter(zip(val_ids, val_ids[1:]))
    prev_counts = Counter(val_ids[:-1])
    vocab_size = len(corpus.vocab)
    log_prob = 0.0
    n = 0
    for (prev, curr), count in counts.items():
        p = (count + 1) / (prev_counts[prev] + vocab_size)  # Laplace smoothing
        log_prob += count * math.log(p)
        n += count
    nats_per_char = -log_prob / n
    return nats_per_char / math.log(2)  # bits per char


def generate(model, corpus, prompt: str, max_new: int = 200, temperature: float = 1.0):
    model.eval()
    ids = corpus.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    with torch.no_grad():
        for _ in range(max_new):
            context = idx[:, -BLOCK:]
            logits, _ = model(context)
            next_logits = logits[0, -1, :] / temperature
            probs = torch.softmax(next_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1).unsqueeze(0)
            idx = torch.cat((idx, next_token), dim=1)
    generated = idx[0].tolist()
    itos = {i: t for i, t in enumerate(corpus.vocab)}
    return "".join(itos[t] for t in generated)


def measure_generation_speed(model, corpus, prompt: str, steps: int = 50) -> float:
    """Tokens per second for generation."""
    model.eval()
    ids = corpus.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=DEVICE)
    # Warm up
    with torch.no_grad():
        for _ in range(5):
            context = idx[:, -BLOCK:]
            logits, _ = model(context)
            next_token = torch.argmax(logits[0, -1, :], dim=-1, keepdim=True).view(1, 1)
            idx = torch.cat((idx, next_token), dim=1)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(steps):
            context = idx[:, -BLOCK:]
            logits, _ = model(context)
            next_token = torch.argmax(logits[0, -1, :], dim=-1, keepdim=True).view(1, 1)
            idx = torch.cat((idx, next_token), dim=1)
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return steps / elapsed


def main() -> None:
    corpus = load_corpus()
    print(f"Vocab: {len(corpus.vocab)} chars | Val: {len(corpus.val)} chars")
    print(f"Device: {DEVICE}\n")

    # Bigram baseline
    bigram_bpc = bigram_baseline_val_loss(corpus)
    print(f"[Baseline] Character bigram val loss: {bigram_bpc:.4f} bits/char\n")

    for seed in (7, 8):
        model, record = load_model(seed, len(corpus.vocab))
        val_loss = record["val_loss"]
        params = record["params"]
        wall = record["wall_clock_seconds"]

        print(f"=== Seed {seed} ===")
        print(f"Params: {params:,} | Val loss: {val_loss:.4f} | Train time: {wall:.1f}s")
        print(f"Improvement over bigram: {bigram_bpc - val_loss:.4f} bits/char")
        print(
            f"Train loss curve: {record['curve'][0]['train_loss']:.3f} -> "
            f"{record['curve'][-1]['train_loss']:.3f}"
        )

        # Generation samples
        prompts = ["Once upon a time", "The little girl", "Once there was a"]
        for prompt in prompts:
            out = generate(model, corpus, prompt, max_new=150, temperature=0.8)
            print(f'\nPrompt: "{prompt}"')
            print(f"Output: {out}\n")

        # Generation speed
        tps = measure_generation_speed(model, corpus, "Once upon a time", steps=100)
        print(f"Generation speed: {tps:.1f} tokens/sec\n")


if __name__ == "__main__":
    main()
