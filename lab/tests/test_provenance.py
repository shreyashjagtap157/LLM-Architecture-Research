"""ML-2 provenance verifier tests.

Synthetic, CPU-local and deterministic: no network, no downloads.  Every row
in a temp registry points at temp artifact directories created for the test,
so the verifier never touches the committed registry or real CI artifacts.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lab.provenance import verify_provenance


def _row(
    *,
    experiment_id: str,
    artifacts: str,
    commit_sha: str = "a" * 40,
    run_url: str = "",
    prev_sha256: str = "",
) -> dict:
    return {
        "experiment_id": experiment_id,
        "date_utc": "2026-12-03T00:00:00Z",
        "gate": "lab_reproducibility",
        "candidate": "cand",
        "hypothesis": "h",
        "commit_sha": commit_sha,
        "config_sha256": "c" * 64,
        "prev_sha256": prev_sha256,
        "dataset": {"name": "synthetic", "manifest_hash": "m" * 64, "rights_use": "research_training"},
        "controls": [],
        "budget": {"params": 1, "train_tokens": 1, "seeds": [1], "wall_clock_seconds": 0.0},
        "results": {"per_seed": [], "mean_delta": 0.0, "max_abs_val_diff": 0.0, "std": 0.0, "ci95": []},
        "verdict": "promoted",
        "evidence_tag": "[REPRODUCED: ...]",
        "artifacts": artifacts,
        "run_url": run_url,
    }


def test_all_good_rows_pass(tmp_path):
    registry = tmp_path / "registry.jsonl"
    good = tmp_path / "results" / "good"
    good.mkdir(parents=True)
    rows = [
        _row(experiment_id="exp-1", artifacts=str(good), run_url="https://github.com/org/repo/actions/runs/1"),
        _row(experiment_id="exp-2", artifacts=str(good)),
    ]
    registry.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")

    result = verify_provenance(str(registry))
    assert result["valid"] is True
    assert result["rows"] == 2
    assert result["failures"] == []


def test_missing_artifact_fails(tmp_path):
    registry = tmp_path / "registry.jsonl"
    rows = [
        _row(experiment_id="exp-1", artifacts=str(tmp_path / "results" / "does_not_exist")),
    ]
    registry.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")

    result = verify_provenance(str(registry))
    assert result["valid"] is False
    assert result["rows"] == 1
    assert len(result["failures"]) == 1
    assert "missing artifact" in result["failures"][0]["reason"]


def test_invalid_commit_sha_fails(tmp_path):
    registry = tmp_path / "registry.jsonl"
    good = tmp_path / "results" / "good"
    good.mkdir(parents=True)
    rows = [
        _row(experiment_id="exp-1", artifacts=str(good), commit_sha="not-a-sha"),
    ]
    registry.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")

    result = verify_provenance(str(registry))
    assert result["valid"] is False
    assert any("commit_sha" in f["reason"] for f in result["failures"])


def test_bad_run_url_fails(tmp_path):
    registry = tmp_path / "registry.jsonl"
    good = tmp_path / "results" / "good"
    good.mkdir(parents=True)
    rows = [
        _row(experiment_id="exp-1", artifacts=str(good), run_url="ftp://not-allowed"),
    ]
    registry.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")

    result = verify_provenance(str(registry))
    assert result["valid"] is False
    assert any("run_url" in f["reason"] for f in result["failures"])


def test_empty_run_url_is_acceptable(tmp_path):
    registry = tmp_path / "registry.jsonl"
    good = tmp_path / "results" / "good"
    good.mkdir(parents=True)
    rows = [
        _row(experiment_id="exp-1", artifacts=str(good), run_url=""),
    ]
    registry.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows), encoding="utf-8")

    result = verify_provenance(str(registry))
    assert result["valid"] is True


def test_empty_registry_is_valid(tmp_path):
    registry = tmp_path / "registry.jsonl"
    registry.write_text("", encoding="utf-8")
    result = verify_provenance(str(registry))
    assert result["valid"] is True
    assert result["rows"] == 0
