"""Property tests for lab/registry.py: append-only ledger, provenance,
tamper-evident chain and verdict vocabulary."""

from __future__ import annotations

import json
import hashlib
from pathlib import Path

import pytest

from lab.registry import (
    append_row,
    build_gate_row,
    load_rows,
    verify_chain,
    VERDICTS,
)


def _sample_verdict(passed: bool = True) -> dict:
    return {
        "gate": "lab_reproducibility",
        "passed": passed,
        "max_abs_curve_diff": 0.0,
        "max_abs_val_diff": 0.0,
        "tolerance": 5e-6,
        "weights_sha256": "abc",
        "failure_mode": "" if passed else "drift beyond tolerance",
        "seed_sensitive": True,
        "reproducible": passed,
        "same_seed": True,
        "same_config": True,
    }


def _make_row(*, experiment_id: str, prev_sha256=None, passed: bool = True) -> dict:
    return build_gate_row(
        experiment_id=experiment_id,
        verdict=_sample_verdict(passed=passed),
        runs=_sample_runs(),
        commit_sha="a" * 40,
        run_url="",
        artifacts=f"results/{experiment_id}/",
        config_sha256="c" * 64,
        dataset_manifest_sha256="m" * 64,
        dataset_name="synthetic",
        hypothesis="deterministic synthetic training reproduces within tolerance",
        prev_sha256=prev_sha256,
    )


def _sample_runs() -> list:
    return [
        {
            "experiment": "lab-det",
            "seed": 20261118,
            "config": {
                "training": {"max_steps": 10, "batch_size": 4},
                "model": {"block_size": 8},
            },
            "params": 1000,
            "active_params": 1000,
            "curve": [{"step": 1, "train_loss": 1.0}, {"step": 10, "train_loss": 0.5}],
            "val_loss": 0.5,
            "weights_sha256": "w1",
            "wall_clock_seconds": 1.5,
        },
        {
            "experiment": "lab-det",
            "seed": 20261118,
            "config": {
                "training": {"max_steps": 10, "batch_size": 4},
                "model": {"block_size": 8},
            },
            "params": 1000,
            "active_params": 1000,
            "curve": [{"step": 1, "train_loss": 1.0}, {"step": 10, "train_loss": 0.5}],
            "val_loss": 0.5,
            "weights_sha256": "w1",
            "wall_clock_seconds": 1.5,
        },
        {
            "experiment": "lab-det",
            "seed": 20261119,
            "config": {
                "training": {"max_steps": 10, "batch_size": 4},
                "model": {"block_size": 8},
            },
            "params": 1000,
            "active_params": 1000,
            "curve": [{"step": 1, "train_loss": 1.2}, {"step": 10, "train_loss": 0.6}],
            "val_loss": 0.6,
            "weights_sha256": "w2",
            "wall_clock_seconds": 1.5,
        },
    ]


def test_append_row_is_append_only(tmp_path):
    target = tmp_path / "registry.jsonl"
    row1 = _make_row(experiment_id="exp-1", prev_sha256="x" * 64)
    row2 = _make_row(experiment_id="exp-2")
    append_row(row1, str(target))
    append_row(row2, str(target))
    lines = target.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["experiment_id"] == "exp-1"
    assert json.loads(lines[1])["experiment_id"] == "exp-2"


def test_build_gate_row_has_required_fields():
    row = _make_row(experiment_id="exp-1")
    required = {
        "experiment_id", "date_utc", "gate", "candidate", "hypothesis",
        "commit_sha", "config_sha256", "prev_sha256", "dataset", "controls",
        "budget", "results", "verdict", "evidence_tag", "artifacts", "run_url",
    }
    assert required <= set(row)
    assert row["verdict"] == "promoted"
    assert row["dataset"]["rights_use"] == "research_training"
    assert len(row["config_sha256"]) == 64
    assert len(row["commit_sha"]) == 40


def test_verdict_vocabulary():
    assert set(VERDICTS) == {"promoted", "not_promoted", "inconclusive", "rejected"}


def test_failed_verdict_maps_to_inconclusive():
    row = _make_row(experiment_id="exp-fail", passed=False)
    assert row["verdict"] == "inconclusive"
    assert "FAILED" in row["evidence_tag"]


def test_tamper_evident_chain(tmp_path):
    target = tmp_path / "registry.jsonl"
    row1 = _make_row(experiment_id="exp-1", prev_sha256="")
    append_row(row1, str(target))
    line1 = target.read_text(encoding="utf-8").splitlines()[0]
    row1_sha = hashlib.sha256(line1.encode("utf-8")).hexdigest()

    row2 = build_gate_row(
        experiment_id="exp-2",
        verdict=_sample_verdict(),
        runs=_sample_runs(),
        commit_sha="b" * 40,
        run_url="",
        artifacts="results/exp-2/",
        config_sha256="c" * 64,
        dataset_manifest_sha256="m" * 64,
        dataset_name="synthetic",
        hypothesis="deterministic synthetic training reproduces within tolerance",
        prev_sha256=row1_sha,
    )
    append_row(row2, str(target))
    assert verify_chain(str(target)) == {"valid": True, "rows": 2}

    # Tamper with the first line's content while keeping JSON valid: the hash
    # of line 0 changes, so line 2's prev_sha256 no longer matches.
    lines = target.read_text(encoding="utf-8").splitlines()
    tampered = lines[0].replace('"experiment_id":"exp-1"', '"experiment_id":"exp-1X"', 1)
    assert tampered != lines[0]
    lines[0] = tampered
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    result = verify_chain(str(target))
    assert result["valid"] is False
    assert result["rows"] == 2
    assert result["failure"] == 1


def test_verify_chain_empty_ledger_is_valid(tmp_path):
    target = tmp_path / "registry.jsonl"
    assert verify_chain(str(target)) == {"valid": True, "rows": 0}


def test_load_rows_missing_file_returns_empty(tmp_path):
    assert load_rows(str(tmp_path / "nonexistent.jsonl")) == []
