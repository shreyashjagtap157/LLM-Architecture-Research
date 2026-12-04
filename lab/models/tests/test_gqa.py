"""Property tests for lab/models/dense.py grouped-query attention (GQA).

All tests use synthetic token ids only — no datasets are downloaded or
materialized.  Every model must be causally sound (changing future tokens
cannot change earlier logits) and deterministic given the same weights and
inputs.
"""

from __future__ import annotations

import torch

from lab.models.dense import DenseDecoder, GQADecoder


def _seed_dense(seed: int = 0):
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=16, block_size=16, n_layer=2, n_head=4, d_model=32, dropout=0.0
    )


def _seed_gqa(seed: int = 0, n_kv_head: int = 1):
    torch.manual_seed(seed)
    return GQADecoder(
        vocab_size=16,
        block_size=16,
        n_layer=2,
        n_head=4,
        n_kv_head=n_kv_head,
        d_model=32,
        dropout=0.0,
    )


def test_gqa_forward_shapes():
    model = _seed_gqa().eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, loss = model(idx)
    assert logits.shape == (2, 8, 16)
    assert loss is None


def test_gqa_forward_with_targets_returns_loss():
    model = _seed_gqa().eval()
    idx = torch.randint(0, 16, (2, 8))
    targets = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, loss = model(idx, targets)
    assert loss is not None and loss.ndim == 0


def test_gqa_forward_rejects_long_context():
    model = _seed_gqa().eval()
    try:
        model(torch.zeros((1, 17), dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("sequences longer than block_size must raise ValueError")


def test_gqa_causality_prefix_perturbation():
    """Changing future tokens must not change earlier logits (causal GQA)."""
    model = _seed_gqa().eval()
    prefix = torch.randint(0, 16, (1, 6))
    longer = torch.cat((prefix, torch.randint(0, 16, (1, 4))), dim=1)
    with torch.no_grad():
        short_logits, _ = model(prefix)
        long_logits, _ = model(longer)
    assert torch.allclose(long_logits[:, :6], short_logits, atol=1e-6)


def test_gqa_deterministic_forward():
    model = _seed_gqa().eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        first, _ = model(idx)
        second, _ = model(idx)
    assert torch.equal(first, second)


def test_gqa_greedy_generation_deterministic():
    model = _seed_gqa().eval()
    start = torch.zeros((1, 3), dtype=torch.long)
    first = model.generate(start, max_new_tokens=4)
    second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_gqa_generation_only_extends_prompt():
    model = _seed_gqa().eval()
    start = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(start, max_new_tokens=5)
    assert torch.equal(out[:, :3], start)
    assert out.shape == (1, 8)


def test_gqa_uses_fewer_params_than_dense_at_same_dims():
    """GQA's efficiency point: fewer KV heads means fewer parameters and a
    smaller KV cache than MHA at identical d_model/n_head/n_layer."""
    dense = _seed_dense()
    gqa = _seed_gqa(n_kv_head=1)
    assert gqa.num_params() < dense.num_params()
    assert gqa.num_active_params() == gqa.num_params()
    assert dense.num_active_params() == dense.num_params()
    assert gqa.num_params() > 0


def test_gqa_group_count_validation():
    """n_head must be divisible by n_kv_head."""
    try:
        GQADecoder(vocab_size=16, block_size=16, n_layer=1, n_head=3, n_kv_head=2, d_model=16)
    except ValueError:
        pass
    else:
        raise AssertionError("n_head not divisible by n_kv_head must raise ValueError")


def test_gqa_mha_is_n_kv_head_equals_n_head_structurally():
    """With n_kv_head == n_head, GQA is a valid config degenerate toward MHA:
    every query head has its own KV head, so K/V projections are full width."""
    gqa_mha = _seed_gqa(n_kv_head=4)
    assert gqa_mha.num_params() > 0
    # n_head must divide n_head; grouping is 1 query head per KV head.
    assert gqa_mha.blocks[0].attn.group_size == 1
