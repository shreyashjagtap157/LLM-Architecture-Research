"""Property tests for lab/eval.py: aggregation, confidence intervals,
perplexity, held-out evaluation and sealed fingerprints.

All tests use synthetic data — no corpora are downloaded or materialized.
"""

from __future__ import annotations

import math

import torch

from lab.eval import aggregate, ci95_from_values, held_out_eval, perplexity, sealed_fingerprint
from lab.models.dense import DenseDecoder


def _make_run(seed: int, val_loss: float, final_train_loss: float) -> dict:
    return {
        "seed": seed,
        "val_loss": val_loss,
        "curve": [{"step": 1, "train_loss": final_train_loss}],
        "config_sha256": "abc",
        "dataset": {"kind": "repeating_pattern", "seed": seed},
        "dataset_manifest_sha256": "def",
        "params": 1000,
        "active_params": 500,
        "weights_sha256": "weights",
    }


def test_aggregate_mean_std_ci95():
    runs = [
        _make_run(0, 2.0, 1.8),
        _make_run(1, 2.4, 2.2),
        _make_run(2, 2.8, 2.6),
    ]
    result = aggregate(runs)
    assert set(result) == {"val_loss", "final_train_loss"}
    vl = result["val_loss"]
    assert vl["n"] == 3
    assert abs(vl["mean"] - 2.4) < 1e-6
    # Sample std of [2.0, 2.4, 2.8] is 0.4
    assert abs(vl["std"] - 0.4) < 1e-6
    assert vl["ci95_lo"] < vl["mean"] < vl["ci95_hi"]
    ftl = result["final_train_loss"]
    assert abs(ftl["mean"] - 2.2) < 1e-6


def test_aggregate_single_run_has_zero_std():
    runs = [_make_run(0, 2.0, 1.8)]
    result = aggregate(runs)
    assert result["val_loss"]["std"] == 0.0
    assert result["val_loss"]["ci95_lo"] == result["val_loss"]["mean"]
    assert result["val_loss"]["ci95_hi"] == result["val_loss"]["mean"]


def test_aggregate_ci95_shrinks_with_more_seeds():
    base = [_make_run(i, 2.0 + 0.1 * i, 1.8 + 0.1 * i) for i in range(3)]
    # Add two more seeds clustered at the mean: same spread, more seeds.
    more = base + [_make_run(3, 2.1, 2.1), _make_run(4, 2.1, 2.1)]
    ci_small = aggregate(base)["val_loss"]
    ci_large = aggregate(more)["val_loss"]
    margin_small = ci_small["ci95_hi"] - ci_small["mean"]
    margin_large = ci_large["ci95_hi"] - ci_large["mean"]
    assert margin_large < margin_small


def test_perplexity_monotonic_and_finite():
    assert perplexity(0.0) == 1.0
    assert perplexity(1.0) == math.exp(1.0)
    assert perplexity(2.0) > perplexity(1.0)
    assert math.isfinite(perplexity(10.0))


def test_ci95_from_values_matches_aggregate():
    values = [2.0, 2.4, 2.8]
    direct = ci95_from_values(values)
    via_aggregate = aggregate([_make_run(i, v, v) for i, v in enumerate(values)])["val_loss"]
    assert direct == via_aggregate


def test_held_out_eval_on_different_domain():
    torch.manual_seed(0)
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2, d_model=16).eval()
    # Held-out domain: markov corpus, different vocab from train domain.
    from lab.data.synthetic import markov_corpus

    corpus = markov_corpus(seed=7, length=2000, vocab_size=16)
    heldout_ids = torch.tensor(corpus.encode(corpus.test), dtype=torch.long)
    loss = held_out_eval(
        model, heldout_ids, block_size=8, batch_size=2, batches=3, seed=0
    )
    assert math.isfinite(loss)
    assert loss > 0.0


def test_sealed_fingerprint_deterministic():
    record = _make_run(0, 2.0, 1.8)
    first = sealed_fingerprint(record)
    second = sealed_fingerprint(record)
    assert first == second
    assert len(first) == 64  # SHA-256 hex


def test_sealed_fingerprint_sensitive_to_change():
    base = _make_run(0, 2.0, 1.8)
    altered = dict(base, val_loss=2.1)
    assert sealed_fingerprint(base) != sealed_fingerprint(altered)

    altered_curve = dict(base, curve=[{"step": 1, "train_loss": 1.9}])
    assert sealed_fingerprint(base) != sealed_fingerprint(altered_curve)
