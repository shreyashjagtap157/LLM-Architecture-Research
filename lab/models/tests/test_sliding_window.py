"""Property tests for lab/models/sliding_window.py: window bounds, causality,
determinism, long-context support, and parameter matching against dense.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import math

import torch

from lab.models.sliding_window import SlidingWindowAttention, SlidingWindowDecoder
from lab.models.sliding_window import SlidingWindowBlock


def _seed_attn(seed: int = 0, d_model: int = 32, n_head: int = 4, window_size: int = 8):
    torch.manual_seed(seed)
    return SlidingWindowAttention(d_model=d_model, n_head=n_head, window_size=window_size, block_size=16)


def test_sliding_window_forward_shapes():
    attn = _seed_attn().eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        out = attn(x)
    assert out.shape == (2, 10, 32)


def test_sliding_window_attends_only_within_window():
    """Each position's attention weights must be zero outside [t-window+1, t]."""
    attn = _seed_attn(window_size=3).eval()
    x = torch.randn(1, 6, 32)
    with torch.no_grad():
        query, key, value = attn.c_attn(x).split(32, dim=2)
        q = query.view(1, 6, 4, 8).transpose(1, 2)
        k = key.view(1, 6, 4, 8).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1)) / math.sqrt(8)
        mask = attn.window_mask[:, :, :6, :6]
        weights = weights.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(weights, dim=-1)
    # Position t should have support only on positions t-window+1..t
    window_size = 3
    for t in range(6):
        allowed_start = max(0, t - window_size + 1)
        for s in range(6):
            if s < allowed_start or s > t:
                assert torch.all(probs[0, :, t, s] == 0.0), f"pos {t} attends to {s} outside window"


def test_sliding_window_causality_prefix_perturbation():
    """Changing future inputs must not change earlier outputs (causal + local)."""
    attn = _seed_attn().eval()
    prefix = torch.randn(1, 6, 32)
    longer = torch.cat((prefix, torch.randn(1, 4, 32)), dim=1)
    with torch.no_grad():
        short_out = attn(prefix)
        long_out = attn(longer)
    assert torch.allclose(long_out[:, :6], short_out, atol=1e-5)


def test_sliding_window_deterministic_forward():
    attn = _seed_attn().eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        first = attn(x)
        second = attn(x)
    assert torch.equal(first, second)


def test_sliding_window_rejects_long_context():
    attn = _seed_attn().eval()
    try:
        attn(torch.zeros((1, 17, 32)))
    except ValueError:
        pass
    else:
        raise AssertionError("sequences longer than block_size must raise ValueError")


def test_sliding_window_decoder_forward_shapes():
    model = SlidingWindowDecoder(vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32, window_size=4).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, loss = model(idx, targets=idx)
    assert logits.shape == (2, 8, 16)
    assert loss is not None


def test_sliding_window_decoder_causality_prefix_perturbation():
    """Changing future tokens must not change earlier logits."""
    torch.manual_seed(0)
    model = SlidingWindowDecoder(vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32, window_size=4).eval()
    prefix = torch.randint(0, 16, (1, 6))
    longer = torch.cat((prefix, torch.randint(0, 16, (1, 4))), dim=1)
    with torch.no_grad():
        short_logits, _ = model(prefix)
        long_logits, _ = model(longer)
    assert torch.allclose(long_logits[:, :6], short_logits, atol=1e-6)


def test_sliding_window_decoder_deterministic():
    model = SlidingWindowDecoder(vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32, window_size=4).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        first, _ = model(idx)
        second, _ = model(idx)
    assert torch.equal(first, second)


def test_sliding_window_decoder_generate_deterministic():
    model = SlidingWindowDecoder(vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32, window_size=4).eval()
    start = torch.zeros((1, 3), dtype=torch.long)
    first = model.generate(start, max_new_tokens=4)
    second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_window_size_one_is_self_attention_only():
    """window_size=1 means each token attends only to itself."""
    torch.manual_seed(0)
    attn = SlidingWindowAttention(d_model=16, n_head=2, window_size=1, block_size=8).eval()
    x = torch.randn(1, 5, 16)
    with torch.no_grad():
        query, key, value = attn.c_attn(x).split(16, dim=2)
        q = query.view(1, 5, 2, 8).transpose(1, 2)
        k = key.view(1, 5, 2, 8).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1)) / math.sqrt(8)
        mask = attn.window_mask[:, :, :5, :5]
        weights = weights.masked_fill(~mask, float("-inf"))
        probs = torch.softmax(weights, dim=-1)
    for t in range(5):
        assert bool(torch.all(probs[0, :, t, t] > 0.9))  # almost all mass on self
        for s in range(5):
            if s != t:
                assert torch.all(probs[0, :, t, s] == 0.0)


def test_parameter_matched_dense_vs_sliding_window():
    """Dense and sliding-window decoders at equal depth/width must carry equal
    params so any long-context difference is attributable to the window lever,
    not capacity."""
    torch.manual_seed(0)
    from lab.models.dense import DenseDecoder

    dense = DenseDecoder(vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32)
    sw = SlidingWindowDecoder(vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32, window_size=4)
    assert dense.num_params() == sw.num_params()
    assert dense.num_params() > 0
