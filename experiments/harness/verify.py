"""Compare runs and decide whether Gate 1's reproducibility clause holds."""

from __future__ import annotations

DEFAULT_TOLERANCE = 5e-6
DEFAULT_MIN_SEED_EFFECT = 1e-3


def curve_map(record: dict) -> dict[int, float]:
    return {int(point["step"]): float(point["train_loss"]) for point in record["curve"]}


def max_abs_curve_diff(a: dict, b: dict) -> float:
    left, right = curve_map(a), curve_map(b)
    if set(left) != set(right):
        raise ValueError("curves cover different steps; the runs are not comparable")
    return max(abs(left[step] - right[step]) for step in left)


def verify(
    a1: dict,
    a2: dict,
    b: dict,
    tolerance: float = DEFAULT_TOLERANCE,
    min_seed_effect: float = DEFAULT_MIN_SEED_EFFECT,
) -> dict:
    """A run pair that reproduces, plus a different seed that must move.

    Requiring divergence under a different seed stops the clause from being
    satisfied by a loop that ignores the seed entirely.
    """
    failure_modes = []
    same_seed = a1["seed"] == a2["seed"]
    if not same_seed:
        failure_modes.append("the two comparison runs used different seeds")
    different_seed = b["seed"] != a1["seed"]
    if not different_seed:
        failure_modes.append("the third run must use a different seed")
    same_config = a1["config_sha256"] == a2["config_sha256"] == b["config_sha256"]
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
        "gate": "gate1_reproducibility",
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
