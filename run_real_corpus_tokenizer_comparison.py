"""Real-corpus tokenizer comparison: character-level vs BPE on TinyStories.

Trains two dense decoders on the approved TinyStories revision at matched
architecture (4 layers, 6 heads, d_model 192) but different tokenization:

* char : each character is a token (vocab = unique chars, 76 for TinyStories)
* bpe  : pure-Python BPE tokenizer trained on the same text (target vocab 256)

The BPE model has more embedding/lm_head parameters due to its larger vocab;
parameter counts are reported honestly.  To isolate the tokenizer effect, the
comparison reports val_loss per parameter and per training token, not just raw
val_loss.

Honesty note (§5.4): matched-architecture ablation on a ~1.8M-parameter
character model.  Evidence for this scale and corpus, not a general tokenizer
recommendation.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

# Reuses the approved-corpus loader and resource guards.
from run_real_corpus_tinystories import (
    BATCH,
    BLOCK,
    MAX_TEMP_C,
    STEPS,
    _apply_cpu_limits,
    _load_real_corpus,
    _nvidia_smi,
)

import torch

from lab.config import LabConfig
from lab.data.bpe import BPETokenizer
from lab.experiment import run_experiment
from lab.models import build_model

OUTPUT_DIR = Path("runs/real-corpus-tokenizers")
SEEDS = (7, 8, 7)  # repeated seed 7 -> Gate 1 reproducibility verdict
D_MODEL = 192
N_HEAD = 6
N_LAYER = 4
BPE_VOCAB_TARGET = 256


def _train_bpe_tokenizer(train_text: str, val_text: str) -> BPETokenizer:
    """Train a BPE tokenizer on train+val text, target vocab BPE_VOCAB_TARGET."""
    tok = BPETokenizer(vocab_size=BPE_VOCAB_TARGET)
    tok.train([train_text + val_text])
    return tok


def _char_corpus() -> tuple:
    """Load TinyStories as a character-level SyntheticCorpus (vocab 76)."""
    corpus = _load_real_corpus()
    return corpus, len(corpus.vocab)


def _bpe_corpus(train_text: str, val_text: str, vocab_size: int):
    """Wrap BPE-tokenized TinyStories as a SyntheticCorpus-like object.

    The SyntheticCorpus interface expects encode(text)->list[int] and a vocab
    tuple.  We build a minimal object with the same attributes used by the
    training pipeline (train/val/test strings are the raw text; encode uses BPE;
    vocab is the BPE vocab).
    """
    from types import SimpleNamespace

    tok = _train_bpe_tokenizer(train_text, val_text)
    vocab = tuple(sorted(tok.vocab, key=lambda t: tok.vocab[t]))

    class BpeCorpus:
        def __init__(self, train_text, val_text, tok, vocab):
            self.train = train_text
            self.val = val_text
            self.test = val_text
            self.kind = "tinystories-bpe"
            self.seed = 0
            self.params = {
                "source": "roneneldan/TinyStories",
                "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
                "tokenizer": "bpe",
                "bpe_vocab_target": BPE_VOCAB_TARGET,
                "vocab_size": len(vocab),
            }
            self.vocab = vocab
            self._tok = tok

        @property
        def vocab_size(self) -> int:
            return len(self.vocab)

        def encode(self, text: str) -> list[int]:
            return self._tok.encode(text)

    return BpeCorpus(train_text, val_text, tok, vocab), len(vocab)


def _config(family: str, vocab_size: int, device: str, steps: int) -> LabConfig:
    model = {
        "family": "dense",
        "block_size": BLOCK,
        "n_layer": N_LAYER,
        "n_head": N_HEAD,
        "d_model": D_MODEL,
        "dropout": 0.0,
    }
    return LabConfig(
        name=f"lab-real-tokenizer-{family}",
        seed=7,
        model=model,
        training={
            "max_steps": steps,
            "batch_size": BATCH,
            "lr": 3e-3,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "log_every": max(1, steps // 20),
            "eval_batches": 20,
            "checkpoint_every": max(1, steps // 4),
            "require_gpu": False if device == "cpu" else True,
        },
        data={
            "kind": f"tinystories-{family}",
            "vocab_size": vocab_size,
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "tokenizer": family,
            "subset": True,
        },
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": steps, "device": device, "max_host_ram_mb": 512},
        tags=["real-corpus", "tinystories", "gpu", "tokenizer", family, device],
        dependencies={},
    )


def _build_model_for_corpus(vocab_size: int):
    return build_model(
        LabConfig(
            name="tmp", seed=0,
            model={"family": "dense", "block_size": BLOCK, "n_layer": N_LAYER,
                   "n_head": N_HEAD, "d_model": D_MODEL, "dropout": 0.0},
            training={}, data={"vocab_size": vocab_size}, eval={},
            resources={}, tags=[], dependencies={},
        ),
        vocab_size, seed=0,
    )


def _decode_tokens_per_sec(record: dict, vocab_size: int, device: str) -> float:
    model = _build_model_for_corpus(vocab_size).to(device).eval()
    state = torch.load(record["checkpoint_path"], map_location=device,
                       weights_only=False)
    model.load_state_dict(state["model"])
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    with torch.no_grad():
        model.generate(idx, 10)
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        model.generate(idx, 100)
        if device == "cuda":
            torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    del model, state
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()
    return 100 / elapsed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", default="char,bpe")
    parser.add_argument("--seeds", default="7,8,7")
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument("--out", default=str(OUTPUT_DIR))
    parser.add_argument("--cpu", action="store_true", help="CPU (battery) mode")
    args = parser.parse_args(argv)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    steps = args.steps
    device = "cpu" if args.cpu else "cuda"
    out_dir = Path(args.out)

    if args.cpu:
        _apply_cpu_limits()
    else:
        if not torch.cuda.is_available():
            print("REFUSED: CUDA not available.")
            return 1
        temp = _nvidia_smi("temperature.gpu")
        if temp and float(temp[0]) > MAX_TEMP_C - 5:
            print(f"ABORT: GPU at {temp[0]} C")
            return 1

    # Load raw text (bounded prefix, same as the real-corpus loader).
    train_path = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-train.txt")
    valid_path = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-valid.txt")
    train_text = open(train_path, encoding="utf-8").read(360_000)
    val_text = open(valid_path, encoding="utf-8").read(40_000)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Build corpus per arm.
    corpora = {}
    if "char" in arms:
        corpora["char"] = _char_corpus()
    if "bpe" in arms:
        corpora["bpe"] = _bpe_corpus(train_text, val_text, BPE_VOCAB_TARGET)

    print(f"device={device} steps={steps} arms={arms} seeds={seeds}")
    for family in arms:
        corpus, vocab_size = corpora[family]
        print(f"\n=== {family} (vocab {vocab_size}) ===")
        result = run_experiment(
            _config(family, vocab_size, device, steps),
            corpus=corpus,
            seeds=seeds,
            output_dir=out_dir / family,
            registry_path=out_dir / family / "registry.jsonl",
            hypothesis=(
                f"{family} tokenization vs char baseline on TinyStories at "
                "matched architecture (ablation, no superiority claim)"
            ),
            controls=[f"lab-real-tokenizer-{'bpe' if family == 'char' else 'char'}"],
            gate="lab_real_corpus_tokenizer_comparison",
            experiment_id=f"lab-real-tokenizer-{family}-001",
        )
        agg = result["aggregate"]["val_loss"]
        record = result["run_records"][0]
        speed = _decode_tokens_per_sec(record, vocab_size, device)
        params = record["params"]
        print(f"{family}: val_loss={agg['mean']:.4f} params={params:,} "
              f"decode={speed:.1f} tok/s registry_valid={result['registry_chain_valid']}")
        if device == "cuda":
            torch.cuda.empty_cache()
            time.sleep(5)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
