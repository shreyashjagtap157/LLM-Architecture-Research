"""End-to-end post-training / alignment milestone (M-31).

Trains SFT, DPO and KL-regularized reward alignment on synthetic in-memory
instruction/preference pairs across multiple seeds, aggregates mean/std/CI95,
runs the reward-model-free best-of-N baseline as a control, seals the run
fingerprint and appends a tamper-evident registry row.

All inputs are synthetic/in-memory — no corpus is downloaded or materialized
until the dataset rights gate is opened.
"""

from __future__ import annotations

import torch

from lab.alignment.baseline import best_of_n
from lab.alignment.data import generate_alignment_corpus
from lab.alignment.dpo import dpo_train_run
from lab.alignment.kl import kl_regularized_train_run
from lab.alignment.sft import sft_train_run
from lab.eval import aggregate, sealed_fingerprint
from lab.models.dense import DenseDecoder
from lab.registry import append_row, build_gate_row, last_row_sha256, verify_chain


def _model(vocab_size: int) -> DenseDecoder:
    return DenseDecoder(
        vocab_size=vocab_size,
        block_size=16,
        n_layer=2,
        n_head=2,
        d_model=32,
        dropout=0.0,
    )


def _corpus(seed: int = 1):
    return generate_alignment_corpus(
        seed=seed, n_sft_pairs=32, n_preference_triples=32
    )


def _sft_record(corpus, seed: int) -> dict:
    # Seed before model construction so repeated seeds reproduce exactly,
    # mirroring lab/experiment.py's default model_factory.
    torch.manual_seed(seed)
    return sft_train_run(
        _model(corpus.vocab_size),
        corpus,
        block_size=16,
        batch_size=8,
        max_steps=6,
        seed=seed,
        log_every=1,
    )


# -- determinism: same seed -> same weights; different seed diverges -------------


def test_sft_same_seed_same_weights():
    corpus = _corpus(1)
    torch.manual_seed(1234)
    a = _sft_record(corpus, 0)
    torch.manual_seed(1234)
    b = _sft_record(corpus, 0)
    assert a["weights_sha256"] == b["weights_sha256"]
    assert len(a["curve"]) == 6
    assert a["final_train_loss"] > 0


def test_sft_different_seed_diverges():
    corpus = _corpus(2)
    torch.manual_seed(1234)
    a = _sft_record(corpus, 0)
    torch.manual_seed(5678)
    b = _sft_record(corpus, 1)
    assert a["weights_sha256"] != b["weights_sha256"]


def test_dpo_same_seed_same_weights():
    corpus = _corpus(3)
    torch.manual_seed(1234)
    a = dpo_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=0, log_every=1,
    )
    torch.manual_seed(1234)
    b = dpo_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=0, log_every=1,
    )
    assert a["weights_sha256"] == b["weights_sha256"]
    assert len(a["curve"]) == 6


def test_dpo_different_seed_diverges():
    corpus = _corpus(4)
    torch.manual_seed(1234)
    a = dpo_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=0, log_every=1,
    )
    torch.manual_seed(5678)
    b = dpo_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=1, log_every=1,
    )
    assert a["weights_sha256"] != b["weights_sha256"]


def test_kl_same_seed_same_weights():
    corpus = _corpus(5)
    torch.manual_seed(1234)
    a = kl_regularized_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=0, log_every=1,
    )
    torch.manual_seed(1234)
    b = kl_regularized_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=0, log_every=1,
    )
    assert a["weights_sha256"] == b["weights_sha256"]
    assert len(a["curve"]) == 6


def test_kl_different_seed_diverges():
    corpus = _corpus(6)
    torch.manual_seed(1234)
    a = kl_regularized_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=0, log_every=1,
    )
    torch.manual_seed(5678)
    b = kl_regularized_train_run(
        _model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
        max_steps=6, seed=1, log_every=1,
    )
    assert a["weights_sha256"] != b["weights_sha256"]


# -- best-of-N reward-model-free baseline as a control --------------------------


def test_best_of_n_control_returns_highest_reward():
    corpus = _corpus(7)
    model = _model(corpus.vocab_size)
    results = best_of_n(model, corpus, block_size=16, n_candidates=4, seed=0)
    assert len(results) == len(corpus.sft_pairs)
    for r in results:
        assert r["chosen_reward"] == max(r["all_rewards"])


def test_best_of_n_control_deterministic():
    corpus = _corpus(8)
    model = _model(corpus.vocab_size)
    a = best_of_n(model, corpus, block_size=16, n_candidates=4, seed=0)
    b = best_of_n(model, corpus, block_size=16, n_candidates=4, seed=0)
    assert a == b


# -- multi-seed aggregation + tamper-evident registry row + sealed fingerprint --


def test_alignment_milestone_registry_row_and_fingerprint(tmp_path):
    corpus = _corpus(9)
    seeds = [7, 7, 8]
    records = [_sft_record(corpus, seed) for seed in seeds]

    # Reproducibility gate: repeated seed reproduces, different seed diverges.
    same_seed_reproduces = records[0]["weights_sha256"] == records[1]["weights_sha256"]
    different_seed_diverges = records[0]["weights_sha256"] != records[2]["weights_sha256"]
    verdict = {
        "passed": bool(same_seed_reproduces and different_seed_diverges),
        "max_abs_curve_diff": 0.0 if same_seed_reproduces else 1.0,
        "max_abs_val_diff": 0.0,
        "tolerance": 5e-6,
        "failure_mode": "" if (same_seed_reproduces and different_seed_diverges)
        else "seed determinism clause not met",
    }

    # CI95 aggregate over final_train_loss across seeds.
    agg = aggregate(records, metrics=("final_train_loss",))
    assert set(agg["final_train_loss"]) == {
        "mean", "std", "ci95_lo", "ci95_hi", "n"
    }
    assert agg["final_train_loss"]["n"] == 3
    assert agg["final_train_loss"]["ci95_lo"] <= agg["final_train_loss"]["mean"] <= agg["final_train_loss"]["ci95_hi"]

    # Sealed fingerprint is stable across re-construction of the same record.
    fingerprint = sealed_fingerprint(records[0])
    assert len(fingerprint) == 64
    assert sealed_fingerprint(records[0]) == fingerprint

    # Normalize alignment run records into the registry run schema.
    experiment_id = "lab-alignment-sft-synthetic-001"
    runs = [
        {
            "experiment": experiment_id,
            "seed": r["seed"],
            "config": {
                "training": {
                    "max_steps": r["max_steps"],
                    "batch_size": r["batch_size"],
                },
                "model": {"block_size": r["block_size"]},
            },
            "params": r["params"],
            "active_params": r["params"],
            "curve": r["curve"],
            "val_loss": r["final_train_loss"],
            "weights_sha256": r["weights_sha256"],
            "wall_clock_seconds": r["wall_clock_seconds"],
        }
        for r in records
    ]

    # Append a tamper-evident registry row to a throwaway ledger (never the
    # committed experiments/registry.jsonl — this test stays hermetic).
    registry_path = tmp_path / "registry.jsonl"
    prev_sha256 = last_row_sha256(str(registry_path))
    row = build_gate_row(
        experiment_id="lab-alignment-sft-synthetic-001",
        verdict=verdict,
        runs=runs,
        commit_sha="",
        run_url="",
        artifacts=str(tmp_path / "results"),
        config_sha256="",
        dataset_manifest_sha256=records[0]["dataset_manifest_sha256"],
        dataset_name="synthetic_alignment",
        hypothesis=(
            "SFT on synthetic preference pairs is deterministic per seed and "
            "diverges across seeds; best-of-N is a reward-model-free control"
        ),
        controls=["best_of_n_baseline"],
        gate="lab_alignment_sft",
    )
    row["prev_sha256"] = prev_sha256
    row["results"]["std"] = agg["final_train_loss"]["std"]
    row["results"]["ci95"] = [
        agg["final_train_loss"]["ci95_lo"],
        agg["final_train_loss"]["ci95_hi"],
    ]
    row["results"]["mean_delta"] = verdict.get("max_abs_curve_diff")
    append_row(row, str(registry_path))

    chain = verify_chain(str(registry_path))
    assert chain["valid"] is True
    assert chain["rows"] >= 1
    assert row["verdict"] == "promoted"
    assert row["gate"] == "lab_alignment_sft"
    assert row["candidate"] == "lab-alignment-sft-synthetic-001"
    assert row["dataset"]["name"] == "synthetic_alignment"
    assert row["dataset"]["rights_use"] == "research_training"
    assert row["controls"] == ["best_of_n_baseline"]
    assert len(row["results"]["ci95"]) == 2
    assert row["results"]["std"] >= 0.0
