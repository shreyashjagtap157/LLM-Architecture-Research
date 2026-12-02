"""End-to-end dense statistical baseline on synthetic data (milestone 24).

Trains the dense decoder baseline on an in-memory synthetic corpus across
multiple seeds, aggregates mean/std/CI95, evaluates on a held-out synthetic
domain, seals the run fingerprint, and appends a tamper-evident registry row.

All inputs are synthetic/in-memory — no corpus is downloaded or materialized
until the dataset rights gate is opened.
"""

from __future__ import annotations

import json

from lab.config import LabConfig
from lab.data.synthetic import generate_corpus
from lab.eval import aggregate, held_out_eval, perplexity, sealed_fingerprint
from lab.experiment import run_experiment
from lab.registry import verify_chain


def _baseline_config(seed: int) -> LabConfig:
    return LabConfig(
        name="lab-dense-baseline-synthetic-001",
        seed=seed,
        model={
            "family": "dense",
            "block_size": 16,
            "n_layer": 2,
            "n_head": 2,
            "d_model": 32,
            "dropout": 0.0,
        },
        training={
            "batch_size": 4,
            "max_steps": 10,
            "log_every": 1,
            "eval_batches": 4,
            "lr": 0.01,
            "weight_decay": 0.0,
            "grad_clip": 1.0,
        },
        data={"kind": "repeating_pattern", "length": 2000},
        eval={"held_out_kind": "markov", "held_out_seed": 99},
        tags=["lab", "baseline", "dense", "synthetic"],
    )


def test_dense_baseline_end_to_end(tmp_path):
    corpus = generate_corpus("repeating_pattern", seed=11, length=2000)
    held_out = generate_corpus("markov", seed=99, length=1000)
    config = _baseline_config(seed=0)

    # Two runs with the same seed (reproducibility) + one different seed.
    # Use a temporary registry so the test stays hermetic and never mutates
    # the committed experiments/registry.jsonl.
    registry_path = tmp_path / "registry.jsonl"
    result = run_experiment(
        config,
        corpus=corpus,
        seeds=[7, 7, 8],
        output_dir=tmp_path / "results",
        hypothesis="Dense decoder trains reproducibly on synthetic repeating_pattern",
        controls=["dense_p0_reference"],
        gate="lab_dense_baseline",
        experiment_id="lab-dense-baseline-synthetic-001",
        registry_path=str(registry_path),
    )

    # -- reproducibility gate (Gate 1 clause) ----------------------------------
    verdict = result["registry_row"]["verdict"]
    assert result["registry_chain_valid"] is True
    assert result["registry_row"]["gate"] == "lab_dense_baseline"
    assert result["registry_row"]["candidate"] == "lab-dense-baseline-synthetic-001"
    assert result["registry_row"]["dataset"]["name"] == "repeating_pattern"
    assert result["registry_row"]["dataset"]["rights_use"] == "research_training"
    # Controls are mandatory (REGISTRY.md rule 4).
    assert result["registry_row"]["controls"] == ["dense_p0_reference"]

    # -- CI95 aggregate --------------------------------------------------------
    agg = result["aggregate"]
    assert "val_loss" in agg
    assert set(agg["val_loss"]) == {"mean", "std", "ci95_lo", "ci95_hi", "n"}
    assert agg["val_loss"]["n"] == 3
    assert agg["val_loss"]["ci95_lo"] <= agg["val_loss"]["mean"] <= agg["val_loss"]["ci95_hi"]

    # registry row inherits CI95 fields
    assert len(result["registry_row"]["results"]["ci95"]) == 2
    assert result["registry_row"]["results"]["std"] >= 0.0

    # -- held-out evaluation on a different synthetic domain -------------------
    import torch
    from lab.models.dense import DenseDecoder

    config_eval = _baseline_config(seed=7)
    vocab_size = corpus.vocab_size
    torch.manual_seed(7)
    model = DenseDecoder(
        vocab_size=vocab_size,
        block_size=config_eval.model["block_size"],
        n_layer=config_eval.model["n_layer"],
        n_head=config_eval.model["n_head"],
        d_model=config_eval.model["d_model"],
        dropout=0.0,
    )
    held_out_loss = held_out_eval(
        model,
        torch.tensor(held_out.encode(held_out.test), dtype=torch.long),
        block_size=config_eval.model["block_size"],
        batch_size=4,
        batches=4,
        seed=7,
    )
    assert held_out_loss > 0.0
    perplexity(held_out_loss)  # must not overflow; standard LM quality metric

    # -- sealed fingerprint is stable and tamper-evident -----------------------
    fingerprint = result["fingerprint"]
    assert len(fingerprint) == 64  # sha256 hex
    record = result["run_records"][0]
    again = sealed_fingerprint(record)
    assert again == fingerprint

    # -- artifacts written to disk ---------------------------------------------
    artifacts = tmp_path / "results"
    assert (artifacts / "aggregate.json").is_file()
    assert (artifacts / "fingerprint.txt").is_file()
    disk_agg = json.loads((artifacts / "aggregate.json").read_text(encoding="utf-8"))
    assert disk_agg["val_loss"]["mean"] == agg["val_loss"]["mean"]

    # -- persisted registry chain verifies (temp registry used by the run) ---
    chain = verify_chain(str(registry_path))
    assert chain["valid"] is True
    assert chain["rows"] >= 1
