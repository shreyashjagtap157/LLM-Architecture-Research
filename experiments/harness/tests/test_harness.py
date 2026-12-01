"""Property tests for the Gate 1 harness.

These must pass before any training number is trusted: causality, split
integrity, config hashing, seed sensitivity, greedy-decode determinism and
append-only ledger behaviour.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from experiments.harness import config as config_mod
from experiments.harness import data as data_mod
from experiments.harness import model as model_mod
from experiments.harness import registry as registry_mod
from experiments.harness import train as train_mod
from experiments.harness import verify as verify_mod

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS = REPO_ROOT / "experiments/v9_character_pilot/tinyshakespeare_30k.txt"


def tiny_config(**overrides) -> config_mod.ExperimentConfig:
    values = dict(
        name="test",
        text_path=str(CORPUS),
        block_size=32,
        n_layer=1,
        n_head=2,
        d_model=16,
        dropout=0.0,
        batch_size=4,
        max_steps=3,
        log_every=1,
        eval_batches=2,
        lr=0.01,
        weight_decay=0.0,
        grad_clip=1.0,
    )
    values.update(overrides)
    return config_mod.ExperimentConfig(**values)


def small_model(vocab_size: int = 11, block_size: int = 8) -> model_mod.TinyGPT:
    torch.manual_seed(0)
    return model_mod.TinyGPT(
        vocab_size=vocab_size,
        block_size=block_size,
        n_layer=1,
        n_head=2,
        d_model=16,
        dropout=0.0,
    )


def _record(seed, losses, val_loss, config_sha="c", weights="w"):
    return {
        "seed": seed,
        "config_sha256": config_sha,
        "curve": [{"step": index + 1, "train_loss": loss} for index, loss in enumerate(losses)],
        "val_loss": val_loss,
        "weights_sha256": weights,
    }


def test_corpus_fixture_exists():
    assert CORPUS.is_file()
    assert CORPUS.stat().st_size > 10_000


def test_config_hash_is_canonical_and_stable():
    first = tiny_config()
    second = config_mod.ExperimentConfig(**json.loads(first.canonical_json()))
    assert first.sha256() == second.sha256()
    assert len(first.sha256()) == 64
    assert first.sha256() != tiny_config(max_steps=4).sha256()


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"name": "x", "bs": 32}), encoding="utf-8")
    with pytest.raises(ValueError):
        config_mod.ExperimentConfig.load(path)


def test_config_rejects_bad_head_split():
    with pytest.raises(ValueError):
        tiny_config(d_model=17, n_head=4)


def test_split_is_positional_and_complete():
    corpus = data_mod.load_corpus(CORPUS, 0.1, 0.1)
    assert corpus.train + corpus.val + corpus.test == corpus.text
    assert len(corpus.val) == int(len(corpus.text) * 0.1)
    assert corpus.vocab_size == len(set(corpus.text))


def test_encode_round_trip_and_rejects_unknown_character():
    corpus = data_mod.load_corpus(CORPUS, 0.1, 0.1)
    ids = corpus.encode(corpus.val[:50])
    assert len(ids) == 50
    assert all(0 <= index < corpus.vocab_size for index in ids)
    with pytest.raises(ValueError):
        corpus.encode("\u0000")


def test_fingerprint_hash_is_stable():
    corpus = data_mod.load_corpus(CORPUS, 0.1, 0.1)
    first = data_mod.fingerprint(corpus, CORPUS)
    second = data_mod.fingerprint(corpus, CORPUS)
    assert data_mod.fingerprint_sha256(first) == data_mod.fingerprint_sha256(second)
    assert first["vocab_size"] == corpus.vocab_size


def test_attention_is_causal():
    model = small_model(block_size=16).eval()
    prefix = torch.randint(0, 11, (1, 6))
    longer = torch.cat((prefix, torch.randint(0, 11, (1, 4))), dim=1)
    with torch.no_grad():
        short_logits, _ = model(prefix)
        long_logits, _ = model(longer)
    assert torch.allclose(long_logits[:, :6], short_logits, atol=1e-6)


def test_forward_rejects_long_context():
    model = small_model(block_size=8).eval()
    with pytest.raises(ValueError):
        model(torch.zeros((1, 9), dtype=torch.long))


def test_greedy_generation_is_deterministic():
    model = small_model().eval()
    start = torch.zeros((1, 3), dtype=torch.long)
    first = model.generate(start, max_new_tokens=4)
    second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_same_seed_repeats_run_and_different_seed_diverges(tmp_path):
    config = tiny_config()
    first = train_mod.train_run(config, seed=7, output=tmp_path / "a.json")
    second = train_mod.train_run(config, seed=7, output=tmp_path / "b.json")
    other = train_mod.train_run(config, seed=8, output=tmp_path / "c.json")
    assert verify_mod.max_abs_curve_diff(first, second) <= verify_mod.DEFAULT_TOLERANCE
    assert first["weights_sha256"] == second["weights_sha256"]
    assert first["weights_sha256"] != other["weights_sha256"]
    assert verify_mod.verify(first, second, other)["passed"] is True


def test_verify_rejects_drift_beyond_tolerance():
    a = _record(1, [1.0, 0.9, 0.8], 0.85)
    drifted = _record(1, [1.0, 0.9, 0.81], 0.85)
    other = _record(2, [1.2, 1.1, 1.0], 1.05)
    verdict = verify_mod.verify(a, drifted, other)
    assert verdict["passed"] is False
    assert "beyond tolerance" in verdict["failure_mode"]


def test_verify_rejects_vacuous_seed_insensitivity():
    a = _record(1, [1.0, 0.9, 0.8], 0.85)
    same = _record(1, [1.0, 0.9, 0.8], 0.85)
    other = _record(2, [1.0, 0.9, 0.8], 0.85)
    verdict = verify_mod.verify(a, same, other)
    assert verdict["reproducible"] is True
    assert verdict["seed_sensitive"] is False
    assert verdict["passed"] is False


def test_verify_rejects_mismatched_steps():
    a = _record(1, [1.0, 0.9], 0.85)
    b = _record(1, [1.0, 0.9, 0.8], 0.85)
    with pytest.raises(ValueError):
        verify_mod.max_abs_curve_diff(a, b)


def test_registry_row_is_single_line_and_schema_shaped(tmp_path):
    run = train_mod.train_run(tiny_config(), seed=3, output=tmp_path / "run.json")
    other = train_mod.train_run(tiny_config(), seed=4, output=tmp_path / "other.json")
    verdict = verify_mod.verify(run, run, other)
    row = registry_mod.build_gate_row(
        experiment_id="test-row",
        verdict=verdict,
        runs=[run, run],
        commit_sha="abc",
        run_url="https://example.invalid/run",
        artifacts="results/test-row/",
    )
    required = {
        "experiment_id",
        "date_utc",
        "gate",
        "candidate",
        "hypothesis",
        "commit_sha",
        "dataset",
        "controls",
        "budget",
        "results",
        "verdict",
        "evidence_tag",
        "artifacts",
    }
    assert required <= set(row)
    assert row["budget"]["params"] > 0
    target = tmp_path / "registry.jsonl"
    registry_mod.append_row(row, str(target))
    registry_mod.append_row(row, str(target))
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["experiment_id"] == "test-row"
