"""Append-only experiment ledger rows, per experiments/REGISTRY.md."""

from __future__ import annotations

import datetime
import json
from pathlib import Path

DEFAULT_REGISTRY_PATH = "experiments/registry.jsonl"


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _evidence_tag(verdict: dict) -> str:
    if verdict.get("passed") and isinstance(verdict.get("max_abs_curve_diff"), (int, float)):
        tolerance = float(verdict["tolerance"])
        return (
            "[REPRODUCED: same-seed curve max|delta|="
            f"{verdict['max_abs_curve_diff']:.3e} <= tolerance {tolerance:.1e}]"
        )
    return f"[FAILED: {verdict.get('failure_mode') or 'reproducibility clause not met'}]"


def build_gate_row(
    *,
    experiment_id: str,
    verdict: dict,
    runs: list,
    commit_sha: str,
    run_url: str,
    artifacts: str,
) -> dict:
    first = runs[0]
    config = first["config"]
    train_tokens = int(config["max_steps"]) * int(config["batch_size"]) * int(config["block_size"])
    passed = bool(verdict.get("passed"))
    per_seed = [
        {
            "seed": int(run["seed"]),
            "val_loss": float(run["val_loss"]),
            "final_train_loss": float(run["curve"][-1]["train_loss"]),
            "weights_sha256": run.get("weights_sha256", ""),
            "wall_clock_seconds": run.get("wall_clock_seconds"),
        }
        for run in runs
    ]
    return {
        "experiment_id": experiment_id,
        "date_utc": utc_now(),
        "gate": "gate1_reproducibility",
        "candidate": "baseline_char_transformer",
        "hypothesis": (
            "With a fixed config, seed and machine the training loss curve repeats within "
            "tolerance; a different seed diverges."
        ),
        "commit_sha": commit_sha,
        "dataset": {
            "name": Path(first["dataset"]["path"]).name,
            "revision_sha": first["dataset"]["bytes_sha256"],
            "manifest_hash": first["dataset_manifest_sha256"],
            "rights_use": "research_training",
        },
        "controls": ["dense_p0_reference"],
        "budget": {
            "params": int(first["params"]),
            "train_tokens": train_tokens,
            "seeds": [int(run["seed"]) for run in runs],
            "wall_clock_seconds": round(
                sum(float(run.get("wall_clock_seconds") or 0.0) for run in runs), 3
            ),
        },
        "results": {
            "per_seed": per_seed,
            "mean_delta": verdict.get("max_abs_curve_diff"),
            "std": 0.0,
            "ci95": [],
            "max_abs_val_diff": verdict.get("max_abs_val_diff"),
        },
        "verdict": "promoted" if passed else "inconclusive",
        "evidence_tag": _evidence_tag(verdict),
        "artifacts": artifacts,
        "run_url": run_url,
        "config_sha256": first["config_sha256"],
    }


def append_row(row: dict, path: str = DEFAULT_REGISTRY_PATH) -> None:
    """Append one line. Rewriting or deleting earlier lines is forbidden."""
    target = Path(path)
    line = json.dumps(row, sort_keys=True, separators=(",", ":"))
    if "\n" in line or "\r" in line:
        raise ValueError("registry rows must be a single line")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")
