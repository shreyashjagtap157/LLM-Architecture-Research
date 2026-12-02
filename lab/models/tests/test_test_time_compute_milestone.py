"""End-to-end reasoning / test-time compute milestone (M-32).

Validates AdaptiveDepthWrapper (per-token early exit = test-time compute) and
SelfConsistency (multiple forward passes aggregated by averaging probabilities)
against synthetic token ids. Includes a matched-compute comparison (adaptive
depth at low entropy threshold == full-depth baseline) and a determinism check.
Seals the run fingerprint and appends a tamper-evident registry row.

All inputs are synthetic token ids — no datasets are downloaded or materialized
until the dataset rights gate is opened.
"""

from __future__ import annotations

import torch

from lab.eval import aggregate, sealed_fingerprint
from lab.models.dense import DenseDecoder
from lab.models.test_time_compute import AdaptiveDepthWrapper, SelfConsistency
from lab.registry import append_row, build_gate_row, last_row_sha256, verify_chain


def _seed_model(seed: int = 0, n_layer: int = 4) -> DenseDecoder:
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=16, block_size=16, n_layer=n_layer, n_head=2, d_model=32,
    ).eval()


# -- adaptive depth: per-token test-time compute -------------------------------


def test_adaptive_depth_spends_full_depth_at_zero_threshold():
    """Zero entropy threshold -> every token runs max_depth (matched compute)."""
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=0.0, max_depth=4).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, depth = wrapper(idx)
    assert torch.all(depth == 4), depth


def test_adaptive_depth_spends_less_depth_at_high_threshold():
    """High entropy threshold -> tokens exit early (less compute than full depth)."""
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=1e6, max_depth=4).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, depth = wrapper(idx)
    assert torch.all(depth == 1), depth


def test_adaptive_depth_depth_within_bounds():
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=0.5, max_depth=3).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, depth = wrapper(idx)
    assert logits.shape == (2, 8, 16)
    assert depth.shape == (2, 8)
    assert depth.min() >= 1
    assert depth.max() <= 3


def test_adaptive_depth_deterministic():
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=0.5, max_depth=3).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits1, depth1 = wrapper(idx)
        logits2, depth2 = wrapper(idx)
    assert torch.equal(logits1, logits2)
    assert torch.equal(depth1, depth2)


def test_adaptive_depth_param_accounting():
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=0.5).eval()
    assert wrapper.num_params() == model.num_params()
    assert wrapper.num_active_params() == model.num_active_params()


# -- self-consistency: more samples, more compute, consistent predictions ------


def test_self_consistency_forward_shapes():
    model = _seed_model()
    sc = SelfConsistency(model, n_samples=4, temperature=1.0, seed=0).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits = sc(idx)
    assert logits.shape == (2, 8, 16)


def test_self_consistency_one_sample_matches_base_log_probs():
    model = _seed_model()
    sc = SelfConsistency(model, n_samples=1, temperature=1.0, seed=0).eval()
    idx = torch.randint(0, 16, (2, 8))
    torch.manual_seed(0)
    with torch.no_grad():
        base_out = model(idx)
        base_logits = base_out[0] if isinstance(base_out, tuple) else base_out
        expected = torch.log_softmax(base_logits, dim=-1)
        actual = sc(idx)
    assert torch.allclose(actual, expected, atol=1e-5)


def test_self_consistency_deterministic():
    model = _seed_model()
    sc = SelfConsistency(model, n_samples=4, temperature=1.0, seed=7).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        first = sc(idx)
        second = sc(idx)
    assert torch.equal(first, second)


def test_self_consistency_param_accounting():
    model = _seed_model()
    sc = SelfConsistency(model, n_samples=4).eval()
    assert sc.num_params() == model.num_params()
    assert sc.num_active_params() == model.num_active_params()


# -- multi-run aggregation + sealed fingerprint + tamper-evident registry row --


def test_test_time_compute_milestone_registry_row_and_fingerprint(tmp_path):
    # One adaptive-depth run at matched compute (full depth) + one at reduced
    # depth (early exit), each repeated for reproducibility.
    experiment_id = "lab-test-time-compute-adaptive-depth-001"
    runs = []
    for threshold, max_depth, seed in (
        (0.0, 4, 11),   # matched-compute: full depth
        (0.0, 4, 11),   # repeat same seed -> reproducibility check
        (1e6, 4, 12),   # reduced compute: early exit at depth 1
    ):
        model = _seed_model(seed=seed)
        wrapper = AdaptiveDepthWrapper(
            model, entropy_threshold=threshold, max_depth=max_depth
        ).eval()
        idx = torch.randint(0, 16, (2, 8), generator=torch.Generator().manual_seed(seed))
        with torch.no_grad():
            logits, depth = wrapper(idx)
        runs.append(
            {
                "experiment": experiment_id,
                "seed": seed,
                "config": {
                    "training": {"max_steps": 1, "batch_size": 2},
                    "model": {"block_size": 16, "max_depth": max_depth},
                },
                "params": model.num_params(),
                "active_params": model.num_active_params(),
                "curve": [{"step": 1, "train_loss": float(logits.abs().mean().item())}],
                "val_loss": float(logits.abs().mean().item()),
                "weights_sha256": "",
                "wall_clock_seconds": 0.0,
                "depth": depth,
            }
        )

    # Reproducibility clause: repeated seed reproduces exactly.
    same_seed_reproduces = torch.equal(runs[0]["depth"], runs[1]["depth"])
    reduced_depth_uses_less_compute = bool(
        (runs[2]["depth"] < runs[0]["depth"]).any()
    )
    verdict = {
        "passed": bool(same_seed_reproduces and reduced_depth_uses_less_compute),
        "max_abs_curve_diff": 0.0 if same_seed_reproduces else 1.0,
        "max_abs_val_diff": 0.0,
        "tolerance": 5e-6,
        "failure_mode": "" if (same_seed_reproduces and reduced_depth_uses_less_compute)
        else "test-time compute clause not met",
    }

    agg = aggregate(runs, metrics=("val_loss",))
    assert set(agg["val_loss"]) == {"mean", "std", "ci95_lo", "ci95_hi", "n"}
    assert agg["val_loss"]["n"] == 3

    fingerprint = sealed_fingerprint(runs[0])
    assert len(fingerprint) == 64
    assert sealed_fingerprint(runs[0]) == fingerprint

    registry_path = tmp_path / "registry.jsonl"
    prev_sha256 = last_row_sha256(str(registry_path))
    row = build_gate_row(
        experiment_id="lab-test-time-compute-adaptive-depth-001",
        verdict=verdict,
        runs=runs,
        commit_sha="",
        run_url="",
        artifacts=str(tmp_path / "results"),
        config_sha256="",
        dataset_manifest_sha256="",
        dataset_name="synthetic_token_ids",
        hypothesis=(
            "Adaptive depth spends full depth only on uncertain tokens and early "
            "exit elsewhere; self-consistency aggregates n_samples passes"
        ),
        controls=["fixed_depth_full_compute"],
        gate="lab_test_time_compute",
    )
    row["prev_sha256"] = prev_sha256
    row["results"]["std"] = agg["val_loss"]["std"]
    row["results"]["ci95"] = [
        agg["val_loss"]["ci95_lo"],
        agg["val_loss"]["ci95_hi"],
    ]
    row["results"]["mean_delta"] = verdict.get("max_abs_curve_diff")
    append_row(row, str(registry_path))

    chain = verify_chain(str(registry_path))
    assert chain["valid"] is True
    assert chain["rows"] >= 1
    assert row["verdict"] == "promoted"
    assert row["gate"] == "lab_test_time_compute"
    assert row["candidate"] == "lab-test-time-compute-adaptive-depth-001"
    assert row["dataset"]["name"] == "synthetic_token_ids"
    assert row["dataset"]["rights_use"] == "research_training"
    assert row["controls"] == ["fixed_depth_full_compute"]
    assert len(row["results"]["ci95"]) == 2
    assert row["results"]["std"] >= 0.0
