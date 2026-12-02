"""Determinism verification for synthetic training runs.

Implements the Gate 1 clause on lab run records:

- two runs, same config and seed, in separate processes:
  every logged train loss agrees within 5e-6 absolute, and validation loss
  agrees with it;
- a third run with a different seed must move the curve by at least 1e-3, so a
  loop that ignores the seed cannot pass.

Cross-machine bitwise equality is not claimed. The contract is same config, same
seed, same runner image.
"""

from __future__ import annotations

from typing import Any, Dict

DEFAULT_TOLERANCE = 5e-6
DEFAULT_MIN_SEED_EFFECT = 1e-3


def curve_map(record: Dict[str, Any]) -> Dict[int, float]:
    return {int(point["step"]): float(point["train_loss"]) for point in record["curve"]}


def max_abs_curve_diff(a: Dict[str, Any], b: Dict[str, Any]) -> float:
    left, right = curve_map(a), curve_map(b)
    if set(left) != set(right):
        raise ValueError("curves cover different steps; the runs are not comparable")
    return max(abs(left[step] - right[step]) for step in left)


def verify(
    a1: Dict[str, Any],
    a2: Dict[str, Any],
    b: Dict[str, Any],
    tolerance: float = DEFAULT_TOLERANCE,
    min_seed_effect: float = DEFAULT_MIN_SEED_EFFECT,
) -> Dict[str, Any]:
    """Decide whether the reproducibility clause holds for three run records."""
    failure_modes: list[str] = []
    same_seed = a1["seed"] == a2["seed"]
    if not same_seed:
        failure_modes.append("the two comparison runs used different seeds")
    different_seed = b["seed"] != a1["seed"]
    if not different_seed:
        failure_modes.append("the third run must use a different seed")
    same_config = (
        a1["config_sha256"] == a2["config_sha256"] == b["config_sha256"]
    )
    if not same_config:
        failure_modes.append("configs differ between runs; the comparison is void")

    curve_diff = max_abs_curve_diff(a1, a2)
    val_diff = abs(float(a1["val_loss"]) - float(a2["val_loss"]))
    seed_effect = max_abs_curve_diff(a1, b)

    reproducible = curve_diff <= tolerance and val_diff <= tolerance
    if not reproducible:
        failure_modes.append("same-seed curves differ beyond tolerance")
    seed_sensitive = seed_effect >= min_seed_effect
    if not seed_sensitive:
        failure_modes.append("a different seed did not move the curve; the test would be vacuous")

    return {
        "gate": "lab_reproducibility",
        "same_seed": same_seed,
        "different_seed": different_seed,
        "same_config": same_config,
        "max_abs_curve_diff": curve_diff,
        "max_abs_val_diff": val_diff,
        "tolerance": tolerance,
        "weights_sha256_identical": a1["weights_sha256"] == a2["weights_sha256"],
        "weights_sha256": a1["weights_sha256"],
        "max_abs_curve_diff_vs_other_seed": seed_effect,
        "min_seed_effect": min_seed_effect,
        "seed_sensitive": seed_sensitive,
        "reproducible": reproducible,
        "passed": bool(reproducible and seed_sensitive and same_seed and same_config),
        "failure_mode": "; ".join(failure_modes),
    }
