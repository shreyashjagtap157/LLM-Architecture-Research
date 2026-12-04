"""Real-corpus SLM training on TinyStories (CPU-only).

Trains a small dense decoder SLM on the approved TinyStories dataset
(datasets/approved/roneneldan-TinyStories/v1.0/) using real corpus material.

Honesty notes (§5.4): a finished run establishes trainability and feasibility
on real data, not model-quality superiority. CPU-only runner — no GPU available
(gap B-2 recorded, not claimed). Dataset-rights gate was opened via human
approval of roneneldan/TinyStories revision f54c09fd.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.config import LabConfig
from lab.data.synthetic import SyntheticCorpus
from lab.experiment import run_experiment
from lab.models.dense import DenseDecoder

TRAIN_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-train.txt")
VALID_PATH = Path("datasets/approved/roneneldan-TinyStories/v1.0/TinyStories-valid.txt")

# Use a manageable subset for CPU-only training (full corpus is ~1.9 GB).
TRAIN_CHARS = 100_000
VAL_CHARS = 10_000


def _load_real_corpus() -> SyntheticCorpus:
    """Load the approved TinyStories corpus into a SyntheticCorpus object.

    Uses character-level tokenization. Reads a manageable subset for CPU-only
    training (full corpus is ~1.9 GB).
    """
    with open(TRAIN_PATH, "r", encoding="utf-8") as f:
        train_text = f.read(TRAIN_CHARS)
    with open(VALID_PATH, "r", encoding="utf-8") as f:
        val_text = f.read(VAL_CHARS)

    all_text = train_text + val_text
    vocab = tuple(sorted(set(all_text)))

    # Positional split: 90% train / 10% val from the loaded train text
    n = len(train_text)
    n_val = max(1, int(n * 0.1))
    n_train = n - n_val

    train_split = train_text[:n_train]
    val_split = train_text[n_train : n_train + n_val]

    return SyntheticCorpus(
        text=all_text,
        vocab=vocab,
        train=train_split,
        val=val_split,
        test=val_split,
        kind="tinystories-real",
        seed=0,
        params={
            "train_chars": len(train_text),
            "val_chars": len(val_text),
            "vocab_size": len(vocab),
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "subset": True,
        },
    )


def _config(name: str, max_steps: int, seed: int, vocab_size: int) -> LabConfig:
    return LabConfig(
        name=name,
        seed=seed,
        model={
            "family": "dense",
            "block_size": 64,
            "n_layer": 2,
            "n_head": 2,
            "d_model": 64,
            "dropout": 0.0,
        },
        training={
            "max_steps": max_steps,
            "batch_size": 4,
            "lr": 3e-3,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "log_every": 10,
            "eval_batches": 20,
        },
        data={
            "kind": "tinystories-real",
            "vocab_size": vocab_size,
            "source": "roneneldan/TinyStories",
            "revision": "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64",
            "subset": True,
        },
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": max_steps, "device": "cpu"},
        tags=["synthetic", "pilot", "real-corpus", "tinystories"],
        dependencies={},
    )


def main() -> None:
    corpus = _load_real_corpus()
    print(
        f"Corpus loaded: {len(corpus.vocab)} vocab, "
        f"{len(corpus.train)} train chars, "
        f"{len(corpus.val)} val chars"
    )

    seeds = [7, 7, 8]  # repeated seed 7 for Gate 1 reproducibility

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        result = run_experiment(
            _config("lab-real-tinystories", len(corpus.train), 7, len(corpus.vocab)),
            corpus=corpus,
            seeds=seeds,
            output_dir=tmp / "runs",
            registry_path=tmp / "registry.jsonl",
            hypothesis=(
                "Dense decoder trains on real TinyStories corpus (real-corpus "
                "SLM feasibility, no superiority claim)"
            ),
            controls=[],
            gate="lab_real_corpus_tinystories",
            experiment_id="lab-real-tinystories-001",
        )
        agg = result["aggregate"].get("val_loss", {})
        record = result["run_records"][0]

    print(json.dumps({
        "dense": {
            "params": record["params"],
            "active_params": record["active_params"],
            "val_loss_mean": agg.get("mean"),
            "val_loss_std": agg.get("std"),
            "registry_chain_valid": result["registry_chain_valid"],
            "fingerprint": result["fingerprint"],
        }
    }, indent=2, sort_keys=True))
    print(
        f"\n=== Real-corpus SLM training (TinyStories, CPU-only) ==="
        f"\nDense decoder val_loss={agg.get('mean', 0):.4f} "
        f"(params={record['params']})"
        f"\nRegistry chain valid={result['registry_chain_valid']}"
        f"\nNo GPU available (CPU-only, gap B-2 recorded, not claimed)"
        f"\nNo superiority claim: synthetic feasibility only (§5.4)"
    )


if __name__ == "__main__":
    main()
