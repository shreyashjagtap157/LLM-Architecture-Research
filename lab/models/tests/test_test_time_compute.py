"""Property tests for lab/models/test_time_compute.py: adaptive depth exit,
self-consistency aggregation, determinism, and parameter accounting.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import torch

from lab.models.dense import DenseDecoder
from lab.models.test_time_compute import AdaptiveDepthWrapper, SelfConsistency


def _seed_model(seed: int = 0):
    torch.manual_seed(seed)
    return DenseDecoder(vocab_size=16, block_size=16, n_layer=4, n_head=2, d_model=32).eval()


def test_adaptive_depth_forward_shapes_and_depth():
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=0.1, max_depth=3).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, depth = wrapper(idx)
    assert logits.shape == (2, 8, 16)
    assert depth.shape == (2, 8)
    assert depth.min() >= 1
    assert depth.max() <= 3


def test_adaptive_depth_low_threshold_uses_full_depth():
    """A near-zero entropy threshold forces max_depth for every token."""
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=0.0, max_depth=4).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, depth = wrapper(idx)
    assert torch.all(depth == 4)


def test_adaptive_depth_high_threshold_exits_early():
    """A huge threshold lets tokens exit at depth 1."""
    model = _seed_model()
    wrapper = AdaptiveDepthWrapper(model, entropy_threshold=1e6, max_depth=4).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, depth = wrapper(idx)
    assert torch.all(depth == 1)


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


def test_self_consistency_forward_shapes():
    model = _seed_model()
    sc = SelfConsistency(model, n_samples=4, temperature=1.0, seed=0).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits = sc(idx)
    assert logits.shape == (2, 8, 16)


def test_self_consistency_n_samples_one_matches_base_log_probs():
    """With one sample, self-consistency output is log-softmax of base logits."""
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


def test_self_consistency_rejects_invalid_n_samples():
    model = _seed_model()
    try:
        SelfConsistency(model, n_samples=0)
    except ValueError:
        pass
    else:
        raise AssertionError("n_samples=0 must raise ValueError")
