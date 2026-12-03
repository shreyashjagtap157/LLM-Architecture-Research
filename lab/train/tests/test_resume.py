"""Checkpoint/resume tests for GRADES.md SP-4.

Synthetic, CPU-local and deterministic: no network, no downloads, no real
datasets.  Verifies that a run resumed from a checkpoint rejoins an
uninterrupted reference curve within tolerance, and that a corrupt or missing
checkpoint falls back to a fresh start instead of silently loading bad state.
"""

from __future__ import annotations

import torch

from lab.config import LabConfig
from lab.data.synthetic import repeating_pattern_corpus
from lab.models.dense import DenseDecoder
from lab.train.resume import train_with_checkpoints

SEED = 7
MAX_STEPS = 25
CHECKPOINT_EVERY = 10
LOG_EVERY = 5


def _config(seed: int = SEED, max_steps: int = MAX_STEPS) -> LabConfig:
    return LabConfig(
        name="resume-sp4",
        seed=seed,
        model={
            "family": "dense_decoder",
            "block_size": 8,
            "n_layer": 1,
            "n_head": 2,
            "d_model": 16,
            "dropout": 0.0,
        },
        training={
            "batch_size": 4,
            "max_steps": max_steps,
            "lr": 3e-3,
            "weight_decay": 0.01,
            "grad_clip": 1.0,
            "log_every": LOG_EVERY,
            "eval_batches": 4,
        },
        data={"kind": "repeating_pattern", "length": 2000},
    )


def _build_model(corpus, seed: int = 0) -> DenseDecoder:
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=corpus.vocab_size,
        block_size=8,
        n_layer=1,
        n_head=2,
        d_model=16,
        dropout=0.0,
    ).train()


def _curve_map(record: dict) -> dict[int, float]:
    return {int(point["step"]): float(point["train_loss"]) for point in record["curve"]}


def test_resumed_run_rejoins_reference_curve(tmp_path):
    corpus = repeating_pattern_corpus(seed=11, length=2000)
    config = _config()

    # Uninterrupted reference run (never checkpointed).
    reference_model = _build_model(corpus, seed=5)
    reference = train_with_checkpoints(
        config,
        reference_model,
        corpus,
        seed=SEED,
        output=tmp_path / "reference.json",
        checkpoint_every=CHECKPOINT_EVERY,
    )

    # First leg: runs to completion while checkpoints accumulate (simulates a
    # run that will be interrupted and resumed later from the same output).
    interrupted_model = _build_model(corpus, seed=5)
    interrupted_out = tmp_path / "interrupted.json"
    train_with_checkpoints(
        config,
        interrupted_model,
        corpus,
        seed=SEED,
        output=interrupted_out,
        checkpoint_every=CHECKPOINT_EVERY,
    )

    # Resume leg: fresh model, same output path -> resumes from the latest
    # verified checkpoint and should rejoin the reference curve.
    resumed_model = _build_model(corpus, seed=99)
    resumed = train_with_checkpoints(
        config,
        resumed_model,
        corpus,
        seed=SEED,
        output=interrupted_out,
        checkpoint_every=CHECKPOINT_EVERY,
    )

    assert resumed["resumed"] is True
    assert resumed["checkpoint_interval"] == CHECKPOINT_EVERY

    ref_curve = _curve_map(reference)
    res_curve = _curve_map(resumed)
    assert set(ref_curve) == set(res_curve), (
        f"step sets differ: reference {sorted(ref_curve)}, resumed {sorted(res_curve)}"
    )
    for step in ref_curve:
        assert abs(ref_curve[step] - res_curve[step]) <= 1e-6, (
            f"curve diverges at step {step}: "
            f"reference {ref_curve[step]}, resumed {res_curve[step]}"
        )
    assert abs(reference["val_loss"] - resumed["val_loss"]) <= 1e-6
    # Deterministic training: final weights must be identical.
    assert resumed["weights_sha256"] == reference["weights_sha256"]


def test_corrupt_checkpoint_starts_fresh(tmp_path):
    corpus = repeating_pattern_corpus(seed=11, length=2000)
    config = _config()
    interrupted_out = tmp_path / "interrupted.json"

    # One complete leg so a valid checkpoint exists.
    model = _build_model(corpus, seed=5)
    train_with_checkpoints(
        config,
        model,
        corpus,
        seed=SEED,
        output=interrupted_out,
        checkpoint_every=CHECKPOINT_EVERY,
    )

    ckpt = tmp_path / "interrupted_checkpoint.pt"
    payload = bytearray(ckpt.read_bytes())
    payload[-50] ^= 0xFF  # corrupt deep in the tensor data region
    ckpt.write_bytes(bytes(payload))

    # Corrupt checkpoint must not be silently loaded: run starts fresh.
    resumed = train_with_checkpoints(
        config,
        _build_model(corpus, seed=99),
        corpus,
        seed=SEED,
        output=interrupted_out,
        checkpoint_every=CHECKPOINT_EVERY,
    )
    assert resumed["resumed"] is False
    assert resumed["curve"], "fresh run must produce a curve"
    assert len(resumed["weights_sha256"]) == 64


def test_missing_checkpoint_starts_fresh(tmp_path):
    corpus = repeating_pattern_corpus(seed=11, length=2000)
    config = _config()
    resumed = train_with_checkpoints(
        config,
        _build_model(corpus, seed=99),
        corpus,
        seed=SEED,
        output=tmp_path / "fresh.json",
        checkpoint_every=CHECKPOINT_EVERY,
    )
    assert resumed["resumed"] is False
    assert len(resumed["curve"]) > 0
    assert resumed["dataset_manifest_sha256"], "dataset manifest hash must be recorded"
