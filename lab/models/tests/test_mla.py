"""Property tests for lab/models/dense.py multi-head latent attention (MLA).

All tests use synthetic token ids only — no datasets are downloaded or
materialized.  Every model must be causally sound (changing future tokens
cannot change earlier logits) and deterministic given the same weights and
inputs.
"""

from __future__ import annotations

import torch

from lab.models.dense import DenseDecoder, MLADecoder


def _seed_dense(seed: int = 0):
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=16, block_size=16, n_layer=2, n_head=4, d_model=32, dropout=0.0
    )


def _seed_mla(seed: int = 0, d_c: int | None = 16):
    torch.manual_seed(seed)
    return MLADecoder(
        vocab_size=16,
        block_size=16,
        n_layer=2,
        n_head=4,
        d_model=32,
        d_c=d_c,
        dropout=0.0,
    )


def test_mla_forward_shapes():
    model = _seed_mla().eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, loss = model(idx)
    assert logits.shape == (2, 8, 16)
    assert loss is None


def test_mla_forward_with_targets_returns_loss():
    model = _seed_mla().eval()
    idx = torch.randint(0, 16, (2, 8))
    targets = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, loss = model(idx, targets)
    assert loss is not None and loss.ndim == 0


def test_mla_forward_rejects_long_context():
    model = _seed_mla().eval()
    try:
        model(torch.zeros((1, 17), dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("sequences longer than block_size must raise ValueError")


def test_mla_causality_prefix_perturbation():
    """Changing future tokens must not change earlier logits (causal MLA)."""
    model = _seed_mla().eval()
    prefix = torch.randint(0, 16, (1, 6))
    longer = torch.cat((prefix, torch.randint(0, 16, (1, 4))), dim=1)
    with torch.no_grad():
        short_logits, _ = model(prefix)
        long_logits, _ = model(longer)
    assert torch.allclose(long_logits[:, :6], short_logits, atol=1e-6)


def test_mla_deterministic_forward():
    model = _seed_mla().eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        first, _ = model(idx)
        second, _ = model(idx)
    assert torch.equal(first, second)


def test_mla_greedy_generation_deterministic():
    model = _seed_mla().eval()
    start = torch.zeros((1, 3), dtype=torch.long)
    first = model.generate(start, max_new_tokens=4)
    second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_mla_generation_only_extends_prompt():
    model = _seed_mla().eval()
    start = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(start, max_new_tokens=5)
    assert torch.equal(out[:, :3], start)
    assert out.shape == (1, 8)


def test_mla_smaller_kv_cache_than_dense_at_same_dims():
    """MLA's efficiency point: the latent KV cache stores d_c scalars per
    position per block instead of 2 * d_model, so it is smaller than dense
    MHA at identical dims (the parameter difference is itself the result)."""
    dense = _seed_dense()
    mla = _seed_mla(d_c=16)
    assert mla.kv_cache_bytes_per_position() < 2 * dense.blocks[0].attn.c_attn.out_features * len(dense.blocks)
    assert mla.num_active_params() == mla.num_params()
    assert dense.num_active_params() == dense.num_params()
    assert mla.num_params() > 0


def test_mla_d_c_defaults_to_half_d_model():
    mla = _seed_mla(d_c=None)
    assert mla.blocks[0].attn.d_c == 16  # 32 // 2


def test_mla_latent_bytes_per_position_matches_d_c():
    mla = _seed_mla(d_c=8)
    assert mla.blocks[0].attn.latent_bytes_per_position() == 8
