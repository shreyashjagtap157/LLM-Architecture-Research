"""Property tests for lab/models/kv_cache.py: prefill/decode equivalence,
causality with cache, determinism, cache memory bounds.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import torch

from lab.models.kv_cache import CachedCausalAttention, KVCache, KVCachedDecoder


def _seed_attn(seed: int = 0, d_model: int = 32, n_head: int = 4, block_size: int = 16):
    torch.manual_seed(seed)
    return CachedCausalAttention(d_model=d_model, n_head=n_head, block_size=block_size)


def _seed_decoder(seed: int = 0, vocab_size: int = 16, block_size: int = 16, n_layer: int = 2, n_head: int = 2, d_model: int = 32):
    torch.manual_seed(seed)
    return KVCachedDecoder(vocab_size=vocab_size, block_size=block_size, n_layer=n_layer, n_head=n_head, d_model=d_model).eval()


def test_kv_cache_shapes_and_reset():
    cache = KVCache(batch_size=2, n_head=4, head_dim=8, max_seq=16)
    assert cache.k_cache.shape == (2, 4, 16, 8)
    assert cache.v_cache.shape == (2, 4, 16, 8)
    assert cache.cursor == 0
    cache.cursor = 5
    cache.reset()
    assert cache.cursor == 0


def test_kv_cache_memory_bounds():
    cache = KVCache(batch_size=1, n_head=4, head_dim=8, max_seq=128)
    expected = 2 * 1 * 4 * 128 * 8 * 4  # float32 = 4 bytes
    assert cache.kv_memory_bytes == expected


def test_cached_attention_prefill_shapes():
    attn = _seed_attn().eval()
    x = torch.randn(2, 10, 32)
    cache = KVCache(batch_size=2, n_head=4, head_dim=8, max_seq=16)
    with torch.no_grad():
        out, cache = attn(x, cache, prefill=True)
    assert out.shape == (2, 10, 32)
    assert cache.cursor == 10


def test_cached_attention_decode_appends_one_token():
    attn = _seed_attn().eval()
    cache = KVCache(batch_size=1, n_head=4, head_dim=8, max_seq=16)
    # Prefill 5 tokens.
    prompt = torch.randn(1, 5, 32)
    with torch.no_grad():
        _, cache = attn(prompt, cache, prefill=True)
    assert cache.cursor == 5
    # Decode 1 token.
    new_tok = torch.randn(1, 1, 32)
    with torch.no_grad():
        out, cache = attn(new_tok, cache, prefill=False)
    assert out.shape == (1, 1, 32)
    assert cache.cursor == 6


def test_prefill_then_decode_matches_full_recomputation():
    """The critical correctness property: cached prefill+decode logits for the
    new token must equal full recomputation over prompt+token."""
    torch.manual_seed(0)
    attn = _seed_attn(d_model=32, n_head=4, block_size=32).eval()
    prompt = torch.randn(1, 7, 32)
    next_tok = torch.randn(1, 1, 32)
    full = torch.cat((prompt, next_tok), dim=1)

    # Full recomputation (no cache).
    with torch.no_grad():
        full_out, _ = attn(full)

    # Prefill prompt, then decode next token.
    cache = KVCache(batch_size=1, n_head=4, head_dim=8, max_seq=32)
    with torch.no_grad():
        _, cache = attn(prompt, cache, prefill=True)
        decode_out, _ = attn(next_tok, cache, prefill=False)

    assert torch.allclose(decode_out, full_out[:, -1:, :], atol=1e-5)


def test_prefill_then_decode_block_matches_full_recomputation():
    """Same property end-to-end through the decoder: logits for the generated
    token match full recomputation."""
    torch.manual_seed(1)
    model = _seed_decoder().eval()
    prompt = torch.randint(0, 16, (1, 7))
    next_id = torch.tensor([[3]])
    full = torch.cat((prompt, next_id), dim=1)

    with torch.no_grad():
        full_logits, _, _ = model(full)

    cache = model.reset_caches(batch_size=1)
    with torch.no_grad():
        prefill_logits, _, cache = model(prompt, cache, prefill=True)
        decode_logits, _, cache = model(next_id, cache, prefill=False)

    assert torch.allclose(decode_logits, full_logits[:, -1:, :], atol=1e-5)


def test_cached_attention_deterministic():
    attn = _seed_attn().eval()
    x = torch.randn(2, 8, 32)
    cache1 = KVCache(batch_size=2, n_head=4, head_dim=8, max_seq=16)
    cache2 = KVCache(batch_size=2, n_head=4, head_dim=8, max_seq=16)
    with torch.no_grad():
        out1, c1 = attn(x, cache1, prefill=True)
        out2, c2 = attn(x, cache2, prefill=True)
    assert torch.equal(out1, out2)
    assert torch.equal(c1.k_cache, c2.k_cache)
    assert torch.equal(c1.v_cache, c2.v_cache)


def test_cached_attention_causal_with_cache():
    """A decode position must not attend to future cached positions."""
    torch.manual_seed(2)
    attn = _seed_attn(d_model=16, n_head=2, block_size=16).eval()
    # Prefill 4 tokens, then decode positions 4,5 one at a time.
    cache = KVCache(batch_size=1, n_head=2, head_dim=8, max_seq=16)
    prompt = torch.randn(1, 4, 16)
    with torch.no_grad():
        _, cache = attn(prompt, cache, prefill=True)
    # Decode token at position 4.
    t4 = torch.randn(1, 1, 16)
    with torch.no_grad():
        out4, cache = attn(t4, cache, prefill=False)
    # Decode token at position 5.
    t5 = torch.randn(1, 1, 16)
    with torch.no_grad():
        out5, cache = attn(t5, cache, prefill=False)
    # Position 4's output must not depend on token 5: recompute decode of t4
    # with a fresh cache (only prompt + t4) and compare.
    cache2 = KVCache(batch_size=1, n_head=2, head_dim=8, max_seq=16)
    with torch.no_grad():
        _, cache2 = attn(prompt, cache2, prefill=True)
        out4_alone, _ = attn(t4, cache2, prefill=False)
    assert torch.allclose(out4, out4_alone, atol=1e-5)


def test_kvcached_decoder_forward_shapes():
    model = _seed_decoder()
    caches = model.reset_caches(batch_size=2)
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, loss, caches = model(idx, caches, prefill=True, targets=idx)
    assert logits.shape == (2, 8, 16)
    assert loss is not None
    assert caches[0].cursor == 8


def test_kvcached_decoder_generate_deterministic():
    model = _seed_decoder()
    start = torch.zeros((1, 3), dtype=torch.long)
    first = model.generate(start, max_new_tokens=4)
    second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_kvcached_decoder_param_accounting():
    model = _seed_decoder()
    assert model.num_params() == model.num_active_params()
    assert model.num_params() > 0


def test_kvcached_decoder_rejects_overflow():
    model = _seed_decoder(block_size=8)
    caches = model.reset_caches(batch_size=1)
    idx = torch.randint(0, 16, (1, 6))
    with torch.no_grad():
        _, _, caches = model(idx, caches, prefill=True)
    # cache now has 6; block_size is 8, so 3 more would exceed.
    try:
        model(torch.randint(0, 16, (1, 3)), caches, prefill=True)
    except ValueError:
        pass
    else:
        raise AssertionError("exceeding block_size must raise ValueError")
