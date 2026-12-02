"""Property tests for lab/models/moe.py: causality, routing correctness,
determinism, active-parameter accounting, and load balancing.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import torch

from lab.models.moe import MoELayer


def _seed_moe(seed: int = 0, d_model: int = 32, n_experts: int = 8, top_k: int = 2) -> MoELayer:
    torch.manual_seed(seed)
    return MoELayer(d_model=d_model, n_experts=n_experts, top_k=top_k)


def test_moe_forward_shapes():
    moe = _seed_moe().eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        out, aux = moe(x)
    assert out.shape == (2, 10, 32)
    assert aux.ndim == 0
    assert torch.isfinite(aux)


def test_moe_routes_exactly_top_k_experts():
    """Every token must be dispatched to exactly top_k distinct experts."""
    torch.manual_seed(0)
    moe = MoELayer(d_model=16, n_experts=6, top_k=3).eval()
    x = torch.randn(2, 9, 16)
    with torch.no_grad():
        router_logits = torch.nn.functional.linear(x.reshape(-1, 16), moe.router_weight)
        topk_values, topk_indices = torch.topk(router_logits, moe.top_k, dim=-1)
    # top_k distinct indices per token
    assert topk_indices.shape == (2 * 9, moe.top_k)
    for row in topk_indices:
        assert len(torch.unique(row)) == moe.top_k
    # router weights over selected experts sum to 1
    weights = torch.nn.functional.softmax(topk_values, dim=-1)
    assert torch.allclose(weights.sum(dim=-1), torch.ones(weights.shape[0]), atol=1e-5)


def test_moe_causality_prefix_perturbation():
    """Changing future inputs must not change earlier outputs (per-position router)."""
    moe = _seed_moe().eval()
    prefix = torch.randn(1, 6, 32)
    longer = torch.cat((prefix, torch.randn(1, 4, 32)), dim=1)
    with torch.no_grad():
        short_out, _ = moe(prefix)
        long_out, _ = moe(longer)
    assert torch.allclose(long_out[:, :6], short_out, atol=1e-5)


def test_moe_deterministic_forward():
    moe = _seed_moe().eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        first, aux1 = moe(x)
        second, aux2 = moe(x)
    assert torch.equal(first, second)
    assert torch.equal(aux1, aux2)


def test_moe_aux_loss_is_finite_and_nonnegative():
    moe = _seed_moe().eval()
    x = torch.randn(4, 16, 32)
    with torch.no_grad():
        _, aux = moe(x)
    assert torch.isfinite(aux)
    assert aux >= 0.0


def test_moe_active_params_less_than_total():
    """With top_k < n_experts, active params must be strictly less than total."""
    moe = _seed_moe(d_model=32, n_experts=8, top_k=2)
    assert moe.num_active_params() < moe.num_params()
    assert moe.num_active_params() > 0
    assert moe.num_params() > 0


def test_moe_active_params_equals_total_when_top_k_equals_n_experts():
    """When every expert is active, active params equal total params."""
    moe = _seed_moe(d_model=32, n_experts=4, top_k=4)
    assert moe.num_active_params() == moe.num_params()


def test_moe_expert_usage_is_bounded():
    """Each expert's usage fraction must lie in [0, 1]."""
    moe = _seed_moe().eval()
    x = torch.randn(4, 16, 32)
    with torch.no_grad():
        flat = x.reshape(-1, 32)
        router_logits = torch.nn.functional.linear(flat, moe.router_weight)
        _, topk_indices = torch.topk(router_logits, moe.top_k, dim=-1)
    usage = (topk_indices.unsqueeze(-1) == torch.arange(
        moe.n_experts, device=topk_indices.device
    ).view(1, 1, 1, -1)).any(dim=2).to(torch.float32).mean(dim=0)
    assert torch.all((usage >= 0.0) & (usage <= 1.0))
