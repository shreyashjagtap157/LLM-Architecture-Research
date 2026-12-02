"""Evaluation metrics, multi-seed confidence intervals, held-out domains,
and sealed-test fingerprints for synthetic run records.

Builds on ``lab/train/run.py`` run records and ``lab/registry.py`` rows. All
inputs are synthetic — no real corpora are downloaded, materialized or trained on.

Provides:
* aggregate(): mean, standard deviation and 95% confidence interval across seeds
  for val_loss and final_train_loss (fills the registry's ci95/std fields).
* perplexity(): exp(val_loss), the standard language-modeling quality metric.
* held_out_eval(): loss of a trained model on a different synthetic domain.
* sealed_fingerprint(): a tamper-evident hash of the key metrics in a run record
  so regressions are detectable without shipping checkpoints.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Dict, Iterable, List, Sequence

from lab.train.run import evaluate


# 95% two-sided normal critical value.  With few seeds (3-5) a t-distribution
# would be wider; this is documented as a normal approximation suitable for
# pilot-scale synthetic experiments, not a certified statistical bound.
_CRITICAL_95 = 1.96


def _as_floats(values: Iterable[float]) -> List[float]:
    return [float(v) for v in values]


def aggregate(
    runs: Sequence[Dict[str, Any]],
    *,
    metrics: Sequence[str] = ("val_loss", "final_train_loss"),
) -> Dict[str, Dict[str, float]]:
    """Aggregate run records across seeds into mean, std and 95% CI.

    Args:
        runs: run records as produced by ``lab.train.run.train_run``.
        metrics: record fields to aggregate. ``"final_train_loss"`` is derived
            from the last curve point when present.

    Returns:
        A dict mapping each metric to {"mean", "std", "ci95_lo", "ci95_hi",
        "n"} where std is the sample standard deviation (0.0 for n<2) and
        ci95 is the normal-approximation interval mean ± 1.96*std/sqrt(n).
    """
    n = len(runs)
    result: Dict[str, Dict[str, float]] = {}
    for metric in metrics:
        values: List[float] = []
        for run in runs:
            if metric == "final_train_loss":
                curve = run.get("curve") or []
                values.append(float(curve[-1]["train_loss"]) if curve else 0.0)
            else:
                values.append(float(run[metric]))
        values = _as_floats(values)
        mean = sum(values) / n if n else 0.0
        if n > 1:
            variance = sum((v - mean) ** 2 for v in values) / (n - 1)
            std = math.sqrt(variance)
        else:
            std = 0.0
        margin = _CRITICAL_95 * std / math.sqrt(n) if n else 0.0
        result[metric] = {
            "mean": round(mean, 6),
            "std": round(std, 6),
            "ci95_lo": round(mean - margin, 6),
            "ci95_hi": round(mean + margin, 6),
            "n": n,
        }
    return result


def perplexity(val_loss: float) -> float:
    """Perplexity from validation loss: exp(val_loss)."""
    loss = float(val_loss)
    # Clamp to avoid overflow on very large losses; pilot losses stay small.
    return math.exp(min(loss, 100.0))


def held_out_eval(
    model,
    heldout_ids,
    *,
    block_size: int,
    batch_size: int,
    batches: int,
    seed: int = 0,
) -> float:
    """Evaluate a trained model on a held-out synthetic domain.

    Reuses ``lab.train.run.evaluate`` (batched, seeded) so held-out results are
    directly comparable to in-domain validation loss. The held-out corpus is a
    different synthetic domain (e.g. markov vs repeating_pattern), never a real
    corpus.

    Returns the mean cross-entropy loss over ``batches`` held-out batches.
    """
    return evaluate(model, heldout_ids, block_size, batch_size, batches, seed)


def sealed_fingerprint(record: Dict[str, Any]) -> str:
    """Tamper-evident hash of the key metrics in a run record.

    Covers config hash, dataset fingerprint, params, active params, final train
    loss, val loss and weights hash. Two records with the same fingerprint are
    provably the same experiment outcome; any drift changes the hash. Useful as
    a sealed regression check: store the fingerprint, fail the build if it moves
    without an explicit, reviewed change.
    """
    digest = hashlib.sha256()
    fields = [
        ("config_sha256", record.get("config_sha256")),
        ("dataset", record.get("dataset")),
        ("dataset_manifest_sha256", record.get("dataset_manifest_sha256")),
        ("params", record.get("params")),
        ("active_params", record.get("active_params")),
        ("final_train_loss", record.get("curve", [])[-1]["train_loss"]
         if record.get("curve") else None),
        ("val_loss", record.get("val_loss")),
        ("weights_sha256", record.get("weights_sha256")),
    ]
    for name, value in fields:
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def ci95_from_values(values: Sequence[float]) -> Dict[str, float]:
    """Mean, std and 95% CI for a raw list of values (helper for registry rows)."""
    values = _as_floats(values)
    n = len(values)
    mean = sum(values) / n if n else 0.0
    if n > 1:
        variance = sum((v - mean) ** 2 for v in values) / (n - 1)
        std = math.sqrt(variance)
    else:
        std = 0.0
    margin = _CRITICAL_95 * std / math.sqrt(n) if n else 0.0
    return {
        "mean": round(mean, 6),
        "std": round(std, 6),
        "ci95_lo": round(mean - margin, 6),
        "ci95_hi": round(mean + margin, 6),
        "n": n,
    }
