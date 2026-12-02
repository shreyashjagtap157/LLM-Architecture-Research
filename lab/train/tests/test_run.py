"""Property tests for lab/train: deterministic synthetic training runs.

All tests use synthetic in-memory corpora and tiny models — no datasets are
downloaded or materialized.
"""

from __future__ import annotations

import json

import torch

from lab.config import LabConfig
from lab.data.synthetic import repeating_pattern_corpus
from lab.models.dense import DenseDecoder
from lab.train.run import train_run
from lab.train.verify import DEFAULT_TOLERANCE, max_abs_curve_diff, verify


def _tiny_config(seed: int = 0) -> LabConfig:
    return LabConfig(
        name="lab-tiny-determinism",
        seed=seed,
        model={"family": "dense", "block_size": 8, "n_layer": 1, "n_head": 2, "d_model": 16},
        training={
            "batch_size": 4,
            "max_steps": 6,
            "log_every": 1,
            "eval_batches": 2,
            "lr": 0.01,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
        },
        data={"kind": "repeating_pattern", "length": 2000},
        tags=["lab", "determinism"],
    )


def _build_model(corpus) -> DenseDecoder:
    torch.manual_seed(0)
    return DenseDecoder(
        vocab_size=corpus.vocab_size,
        block_size=8,
        n_layer=1,
        n_head=2,
        d_model=16,
        dropout=0.0,
    )


def _make_record(seed, losses, val_loss, config_sha="c", weights="w"):
    return {
        "seed": seed,
        "config_sha256": config_sha,
        "curve": [{"step": i + 1, "train_loss": loss} for i, loss in enumerate(losses)],
        "val_loss": val_loss,
        "weights_sha256": weights,
    }


def test_same_seed_repeats_and_different_seed_diverges(tmp_path):
    corpus = repeating_pattern_corpus(seed=11, length=2000, block="abcd")
    config = _tiny_config()
    first = train_run(
        config, _build_model(corpus), corpus, seed=7, output=tmp_path / "a.json"
    )
    second = train_run(
        config, _build_model(corpus), corpus, seed=7, output=tmp_path / "b.json"
    )
    other = train_run(
        config, _build_model(corpus), corpus, seed=8, output=tmp_path / "c.json"
    )

    from lab.train.verify import max_abs_curve_diff

    assert max_abs_curve_diff(first, second) <= DEFAULT_TOLERANCE
    assert first["weights_sha256"] == second["weights_sha256"]
    assert first["weights_sha256"] != other["weights_sha256"]

    verdict = verify(first, second, other)
    assert verdict["passed"] is True
    assert verdict["reproducible"] is True
    assert verdict["seed_sensitive"] is True


def test_verify_rejects_drift_beyond_tolerance():
    a = _make_record(1, [1.0, 0.9, 0.8], 0.85)
    drifted = _make_record(1, [1.0, 0.9, 0.81], 0.85)
    other = _make_record(2, [1.2, 1.1, 1.0], 1.05)
    verdict = verify(a, drifted, other)
    assert verdict["passed"] is False
    assert "beyond tolerance" in verdict["failure_mode"]


def test_verify_rejects_vacuous_seed_insensitivity():
    a = _make_record(1, [1.0, 0.9, 0.8], 0.85)
    same = _make_record(1, [1.0, 0.9, 0.8], 0.85)
    other = _make_record(2, [1.0, 0.9, 0.8], 0.85)
    verdict = verify(a, same, other)
    assert verdict["reproducible"] is True
    assert verdict["seed_sensitive"] is False
    assert verdict["passed"] is False


def test_run_record_contains_required_fields(tmp_path):
    corpus = repeating_pattern_corpus(seed=3, length=800, block="wxyz")
    config = _tiny_config()
    record = train_run(
        config, _build_model(corpus), corpus, seed=5, output=tmp_path / "run.json"
    )
    required = {
        "experiment", "seed", "config", "config_sha256", "dataset",
        "dataset_manifest_sha256", "params", "active_params", "curve",
        "val_loss", "weights_sha256", "wall_clock_seconds", "environment",
    }
    assert required <= set(record)
    assert len(record["config_sha256"]) == 64
    assert len(record["weights_sha256"]) == 64
    assert record["params"] > 0
    assert record["curve"][0]["step"] == 1

    # The written file is valid JSON and re-reads identically.
    written = json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))
    assert written == record


def test_corpus_fingerprint_is_recorded():
    corpus = repeating_pattern_corpus(seed=3, length=800, block="wxyz")
    fp = corpus.fingerprint
    assert fp["kind"] == "repeating_pattern"
    assert fp["seed"] == 3
    assert len(fp["bytes_sha256"]) == 64
    assert fp["train_characters"] + fp["val_characters"] + fp["test_characters"] == fp[
        "characters_total"
    ]


def test_independent_replay_reproduces_record(tmp_path):
    """Re-running from the recorded config/seed/corpus reproduces the record."""
    corpus = repeating_pattern_corpus(seed=3, length=800, block="wxyz")
    config = _tiny_config()
    record = train_run(
        config, _build_model(corpus), corpus, seed=5, output=tmp_path / "run.json"
    )

    # Independent replay: rebuild model/corpus from the same config + seed,
    # re-train, and compare the run record.
    replayed = train_run(
        config, _build_model(corpus), corpus, seed=5, output=tmp_path / "replay.json"
    )
    assert replayed["config_sha256"] == record["config_sha256"]
    assert replayed["weights_sha256"] == record["weights_sha256"]
    assert replayed["val_loss"] == record["val_loss"]
    assert replayed["curve"] == record["curve"]
