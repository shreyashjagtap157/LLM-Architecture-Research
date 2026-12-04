"""Property tests for lab/experiment.py: end-to-end reproducible experiment
harness — config hash, per-seed runs, multi-seed aggregation, sealed
fingerprint, and append-only tamper-evident registry chain.

All tests use synthetic in-memory corpora — no datasets are downloaded or
materialized.
"""

from __future__ import annotations

import json

from lab.config import LabConfig
from lab.data.synthetic import repeating_pattern_corpus
from lab.experiment import run_experiment
from lab.telemetry import Telemetry


def _config(corpus, seed: int = 0, name: str = "lab-exp-test") -> LabConfig:
    return LabConfig(
        name=name,
        seed=seed,
        model={
            "family": "dense",
            "d_model": 32,
            "n_head": 2,
            "n_layer": 2,
            "block_size": 16,
            "vocab_size": corpus.vocab_size,
        },
        training={"max_steps": 20, "batch_size": 4, "lr": 3e-3, "eval_batches": 4},
        data={"kind": "repeating_pattern", "length": 2000},
        eval={"metrics": ["val_loss"]},
        resources={"max_steps": 20, "device": "cpu"},
        tags=["synthetic"],
    )


def test_run_experiment_produces_records_and_aggregate(tmp_path):
    corpus = repeating_pattern_corpus(seed=0, length=2000)
    config = _config(corpus)
    result = run_experiment(
        config,
        corpus=corpus,
        seeds=[0, 0, 1],
        output_dir=str(tmp_path / "runs"),
        registry_path=str(tmp_path / "registry.jsonl"),
    )
    assert len(result["run_records"]) == 3
    for record in result["run_records"]:
        assert record["config_sha256"] == config.sha256()
        assert record["dataset"] == corpus.fingerprint
        assert "val_loss" in record and record["val_loss"] > 0
        assert "weights_sha256" in record and record["weights_sha256"]

    agg = result["aggregate"]
    assert "val_loss" in agg
    assert agg["val_loss"]["n"] == 3
    assert agg["val_loss"]["mean"] > 0
    assert agg["val_loss"]["ci95_lo"] <= agg["val_loss"]["mean"] <= agg["val_loss"]["ci95_hi"]


def test_run_experiment_sealed_fingerprint_deterministic(tmp_path):
    corpus = repeating_pattern_corpus(seed=0, length=2000)
    config = _config(corpus)
    first = run_experiment(
        config, corpus=corpus, seeds=[0, 0, 1],
        output_dir=str(tmp_path / "a"),
        registry_path=str(tmp_path / "registry.jsonl"),
    )
    second = run_experiment(
        config, corpus=corpus, seeds=[0, 0, 1],
        output_dir=str(tmp_path / "b"),
        registry_path=str(tmp_path / "registry.jsonl"),
    )
    assert first["fingerprint"] == second["fingerprint"]
    assert len(first["fingerprint"]) == 64


def test_run_experiment_registry_chain_valid(tmp_path):
    corpus = repeating_pattern_corpus(seed=0, length=2000)
    config = _config(corpus, name="chain-test")
    result = run_experiment(
        config,
        corpus=corpus,
        seeds=[0, 0, 1],
        output_dir=str(tmp_path / "runs"),
        registry_path=str(tmp_path / "registry.jsonl"),
    )
    assert result["registry_chain_valid"] is True
    row = result["registry_row"]
    assert row["experiment_id"] == "chain-test"
    assert row["config_sha256"] == config.sha256()
    assert row["verdict"] in ("promoted", "inconclusive")
    assert "prev_sha256" in row


def test_run_experiment_rejects_empty_seeds():
    corpus = repeating_pattern_corpus(seed=0, length=2000)
    config = _config(corpus)
    try:
        run_experiment(config, corpus=corpus, seeds=[], output_dir="/tmp/exp-empty")
    except ValueError:
        pass
    else:
        raise AssertionError("empty seeds must raise ValueError")

    try:
        run_experiment(config, corpus=corpus, seeds=[5], output_dir="/tmp/exp-single")
    except ValueError:
        pass
    else:
        raise AssertionError("single distinct seed must raise ValueError")


def test_run_experiment_emits_telemetry_events(tmp_path):
    corpus = repeating_pattern_corpus(seed=0, length=2000)
    config = _config(corpus)
    tel = Telemetry(stdout=False, file_path=str(tmp_path / "telemetry.jsonl"))
    result = run_experiment(
        config,
        corpus=corpus,
        seeds=[0, 0, 1],
        output_dir=str(tmp_path / "runs"),
        registry_path=str(tmp_path / "registry.jsonl"),
        telemetry=tel,
    )
    tel.flush()

    events = [
        json.loads(line)["event"]
        for line in (tmp_path / "telemetry.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    assert "lab.experiment.start" in events
    assert "lab.experiment.aggregate" in events
    assert "lab.experiment.verdict" in events
    assert "lab.experiment.registry_row" in events
    assert "lab.experiment.end" in events

    # Per-seed run contexts delegate to train_run events.
    assert "lab.train.run.start" in events
    assert "lab.train.run.end" in events
    assert result["registry_chain_valid"] is True
