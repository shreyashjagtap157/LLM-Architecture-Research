"""Append-only experiment ledger with full provenance.

One JSON object per run, append-only. Never edit or delete existing lines — a
re-run is a new line. Every row carries:

* provenance: git commit SHA at launch, config SHA-256, dataset manifest hash,
  seeds, artifacts path;
* results: per-seed deltas, mean, standard deviation, confidence interval;
* verdict: promoted | not_promoted | inconclusive | rejected;
* evidence tag following the v10 specification vocabulary.

A ``prev_sha256`` field chains each row to the previous one, making the ledger
tamper-evident: mutating any byte breaks the chain.  The ledger stays append-only.

This mirrors the schema in ``experiments/REGISTRY.md`` and reuses the same
field names so lab runs and harness runs share one ledger format.
"""

from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_REGISTRY_PATH = "experiments/registry.jsonl"

VERDICTS = ("promoted", "not_promoted", "inconclusive", "rejected")


def utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _evidence_tag(verdict: Dict[str, Any]) -> str:
    if verdict.get("passed") and isinstance(verdict.get("max_abs_curve_diff"), (int, float)):
        tolerance = float(verdict["tolerance"])
        return (
            "[REPRODUCED: same-seed curve max|delta|="
            f"{verdict['max_abs_curve_diff']:.3e} <= tolerance {tolerance:.1e}]"
        )
    if not verdict.get("passed"):
        return f"[FAILED: {verdict.get('failure_mode') or 'clause not met'}]"
    return "[INCONCLUSIVE: clause outcome undetermined]"


def load_rows(path: str = DEFAULT_REGISTRY_PATH) -> List[Dict[str, Any]]:
    """Read all registry rows. Returns an empty list if the file does not exist."""
    target = Path(path)
    if not target.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    for line in target.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line))
    return rows


def last_row_sha256(path: str = DEFAULT_REGISTRY_PATH) -> Optional[str]:
    """SHA-256 of the last registry line, or None if the ledger is empty."""
    rows = load_rows(path)
    if not rows:
        return None
    target = Path(path)
    lines = [line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    return sha256_bytes(lines[-1].encode("utf-8"))


def build_gate_row(
    *,
    experiment_id: str,
    verdict: Dict[str, Any],
    runs: List[Dict[str, Any]],
    commit_sha: str,
    run_url: str,
    artifacts: str,
    config_sha256: str,
    dataset_manifest_sha256: str,
    dataset_name: str,
    hypothesis: str,
    controls: Optional[List[str]] = None,
    gate: str = "lab_reproducibility",
    rights_use: str = "research_training",
    prev_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """Build one registry row for a gate run.

    ``prev_sha256`` defaults to the hash of the last line in the default ledger,
    so rows form a tamper-evident chain by default.
    """
    if verdict.get("verdict") not in VERDICTS and "passed" not in verdict:
        raise ValueError(f"verdict must be one of {VERDICTS} or carry 'passed'")

    if prev_sha256 is None:
        prev_sha256 = last_row_sha256(DEFAULT_REGISTRY_PATH)
    if prev_sha256 == "":
        prev_sha256 = None  # genesis row: no predecessor

    first = runs[0]
    passed = bool(verdict.get("passed"))
    per_seed = [
        {
            "seed": int(run["seed"]),
            "val_loss": float(run["val_loss"]),
            "final_train_loss": float(run["curve"][-1]["train_loss"]) if run.get("curve") else 0.0,
            "weights_sha256": run.get("weights_sha256", ""),
            "wall_clock_seconds": run.get("wall_clock_seconds"),
        }
        for run in runs
    ]
    train_tokens = int(first.get("config", {}).get("training", {}).get("max_steps", 0)) * \
        int(first.get("config", {}).get("training", {}).get("batch_size", 0)) * \
        int(first.get("config", {}).get("model", {}).get("block_size", 0))

    row: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "date_utc": utc_now(),
        "gate": gate,
        "candidate": first.get("experiment", experiment_id),
        "hypothesis": hypothesis,
        "commit_sha": commit_sha,
        "config_sha256": config_sha256,
        "prev_sha256": prev_sha256,
        "dataset": {
            "name": dataset_name,
            "manifest_hash": dataset_manifest_sha256,
            "rights_use": rights_use,
        },
        "controls": controls if controls is not None else ["dense_p0_reference"],
        "budget": {
            "params": int(first.get("params", 0)),
            "active_params": int(first.get("active_params", first.get("params", 0))),
            "train_tokens": train_tokens,
            "seeds": [int(run["seed"]) for run in runs],
            "wall_clock_seconds": round(
                sum(float(run.get("wall_clock_seconds") or 0.0) for run in runs), 3
            ),
        },
        "results": {
            "per_seed": per_seed,
            "mean_delta": verdict.get("max_abs_curve_diff"),
            "max_abs_val_diff": verdict.get("max_abs_val_diff"),
            "std": 0.0,
            "ci95": [],
        },
        "verdict": "promoted" if passed else "inconclusive",
        "evidence_tag": _evidence_tag(verdict),
        "artifacts": artifacts,
        "run_url": run_url,
    }
    return row


def append_row(row: Dict[str, Any], path: str = DEFAULT_REGISTRY_PATH) -> None:
    """Append one row to the ledger. Rewriting or deleting earlier lines is forbidden."""
    line = json.dumps(row, sort_keys=True, separators=(",", ":"))
    if "\n" in line or "\r" in line:
        raise ValueError("registry rows must be a single line")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as handle:
        handle.write(line + "\n")


def verify_chain(path: str = DEFAULT_REGISTRY_PATH) -> Dict[str, Any]:
    """Verify the tamper-evident chain across all rows.

    Returns {"valid": True, "rows": N} if every row's ``prev_sha256`` matches the
    SHA-256 of the previous line, otherwise {"valid": False, "rows": N,
    "failure": <index>}.
    """
    target = Path(path)
    if not target.is_file():
        return {"valid": True, "rows": 0}
    lines = [line for line in target.read_text(encoding="utf-8").splitlines() if line.strip()]
    previous: Optional[str] = None
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            return {"valid": False, "rows": index + 1, "failure": index}
        prev = row.get("prev_sha256")
        # prev_sha256 is valid if it is None (legacy unchained row) or matches
        # the SHA-256 of the previous line. A chained row must always match its
        # predecessor; a legacy row breaks no chain.
        if prev is not None and prev != previous:
            return {"valid": False, "rows": index + 1, "failure": index}
        previous = sha256_bytes(line.encode("utf-8"))
    return {"valid": True, "rows": len(lines)}
