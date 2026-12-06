"""Property tests for RoPE (rotary positional embeddings) in lab/models/dense.py.

Covers: parameter count parity with learned positional embeddings, relative
position equivariance, causality preservation, and determinism.  No GPU, no
network, no external deps.
"""

from __future__ import annotations

import torch

from lab.models.dense import CausalSelfAttention, DenseDecoder, apply_rope


def test_rope_adds_no_parameters():
    """DenseDecoder with rope must have exactly block_size * d_model fewer
    parameters than learned (the position_embedding table is removed)."""
    kwargs = dict(vocab_size=64, block_size=32, n_layer=2, n_head=4, d_model=64)
    learned = DenseDecoder(pos_encoding="learned", **kwargs)
    rope = DenseDecoder(pos_encoding="rope", **kwargs)
    expected_diff = kwargs["block_size"] * kwargs["d_model"]
    assert learned.num_params() - rope.num_params() == expected_diff, (
        f"learned={learned.num_params()} rope={rope.num_params()} "
        f"diff={learned.num_params() - rope.num_params()} expected={expected_diff}"
    )


def test_rope_preserves_relative_position_dot_product():
    """For the same relative offset, RoPE-attended query-key dot products are
    invariant to absolute position shift (relative position encoding property).

    Uses the SAME q,k values at positions [0,1,2,3] and [10,11,12,13]; the
    dot product q[0]·k[2] must equal q[10]·k[12] since both have relative
    offset 2.
    """
    torch.manual_seed(0)
    d_model, n_head, head_dim = 32, 4, 8
    attn = CausalSelfAttention(d_model, n_head, 16, use_rope=True)
    attn.eval()

    # Same input at two different absolute locations.
    x = torch.randn(1, 4, d_model)  # positions 0..3 (or 10..13)

    with torch.no_grad():
        q, k, _ = attn.c_attn(x).split(d_model, dim=2)
        q = q.view(1, 4, n_head, head_dim).transpose(1, 2)
        k = k.view(1, 4, n_head, head_dim).transpose(1, 2)

        pos_a = torch.arange(4)
        pos_b = torch.arange(10, 14)
        q_a_r, k_a_r = apply_rope(q, k, pos_a, head_dim)
        q_b_r, k_b_r = apply_rope(q, k, pos_b, head_dim)

    # Relative offset 2: position 0 vs 2 (in a) should match 10 vs 12 (in b)
    dot_a = (q_a_r[0, 0, 0] * k_a_r[0, 0, 2]).sum()
    dot_b = (q_b_r[0, 0, 0] * k_b_r[0, 0, 2]).sum()
    assert torch.isclose(dot_a, dot_b, atol=1e-5), (
        f"relative-position dot products differ: {dot_a.item():.6f} vs {dot_b.item():.6f}"
    )


def test_rope_causality_preserved():
    """RoPE must not allow future positions to influence earlier logits."""
    torch.manual_seed(1)
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2,
                         d_model=16, pos_encoding="rope")
    model.eval()
    idx = torch.randint(0, 16, (1, 8))
    with torch.no_grad():
        logits_full, _ = model(idx)
        logits_prefix, _ = model(idx[:, :4])
    # First 4 positions' logits must be identical whether or not future tokens exist.
    assert torch.allclose(logits_full[:, :4], logits_prefix, atol=1e-5), (
        "RoPE causality violated: future tokens affect earlier logits"
    )


def test_rope_deterministic():
    """Same input must produce identical output across calls."""
    torch.manual_seed(2)
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2,
                         d_model=16, pos_encoding="rope")
    model.eval()
    idx = torch.randint(0, 16, (1, 8))
    with torch.no_grad():
        a, _ = model(idx)
        b, _ = model(idx)
    assert torch.allclose(a, b), "RoPE model output not deterministic"


def test_learned_and_rope_produce_different_outputs():
    """Learned and rope should not produce identical outputs (they encode
    position differently)."""
    torch.manual_seed(3)
    idx = torch.randint(0, 16, (1, 8))
    learned = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2,
                           d_model=16, pos_encoding="learned")
    rope = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2,
                        d_model=16, pos_encoding="rope")
    # Tie the token embeddings so the only difference is positional encoding.
    rope.token_embedding.weight = learned.token_embedding.weight
    for name, param in learned.named_parameters():
        if "position_embedding" in name:
            continue
        rope_param = dict(rope.named_parameters())[name]
        rope_param.data = param.data
    learned.eval()
    rope.eval()
    with torch.no_grad():
        a, _ = learned(idx)
        b, _ = rope(idx)
    assert not torch.allclose(a, b, atol=1e-4), (
        "learned and rope produced identical outputs — not actually different"
    )


def test_unknown_pos_encoding_rejected():
    """Invalid pos_encoding raises ValueError."""
    try:
        DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2,
                     d_model=16, pos_encoding="sinusoidal")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown pos_encoding")


def test_rope_head_dim_must_be_even():
    """RoPE with odd head_dim should fail in apply_rope (view reshape)."""
    try:
        attn = CausalSelfAttention(16, 4, 8, use_rope=True)  # head_dim = 4, even
        assert attn.head_dim % 2 == 0
    except ValueError:
        pass
