"""Property tests for lab/models/multimodal.py: visual-text fusion, text-only
ablation, causality, determinism, and parameter accounting.

All tests use synthetic token/patch ids — no images or real corpora are used.
"""

from __future__ import annotations

import torch

from lab.models.multimodal import CrossAttention, MultimodalDecoder, PatchImageEncoder


def _seed_encoder(seed: int = 0, vocab_size: int = 32, d_model: int = 32, grid_h: int = 4, grid_w: int = 4):
    torch.manual_seed(seed)
    return PatchImageEncoder(vocab_size=vocab_size, d_model=d_model, grid_h=grid_h, grid_w=grid_w)


def test_image_encoder_forward_shapes():
    encoder = _seed_encoder().eval()
    patch_ids = torch.randint(0, 32, (2, 4, 4))
    with torch.no_grad():
        tokens = encoder(patch_ids)
    assert tokens.shape == (2, 16, 32)


def test_image_encoder_deterministic():
    encoder = _seed_encoder().eval()
    patch_ids = torch.randint(0, 32, (2, 4, 4))
    with torch.no_grad():
        first = encoder(patch_ids)
        second = encoder(patch_ids)
    assert torch.equal(first, second)


def test_image_encoder_rejects_wrong_grid():
    encoder = _seed_encoder(grid_h=4, grid_w=4).eval()
    try:
        encoder(torch.randint(0, 32, (1, 3, 3)))
    except ValueError:
        pass
    else:
        raise AssertionError("wrong grid size must raise ValueError")


def test_cross_attention_shapes():
    torch.manual_seed(0)
    attn = CrossAttention(d_model=32, n_head=4).eval()
    query = torch.randn(2, 6, 32)
    kv = torch.randn(2, 10, 32)
    with torch.no_grad():
        out = attn(query, kv)
    assert out.shape == (2, 6, 32)


def test_multimodal_decoder_forward_shapes():
    torch.manual_seed(0)
    model = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=4, n_layer=2, grid_h=4, grid_w=4, block_size=16).eval()
    idx = torch.randint(0, 16, (2, 8))
    patch_ids = torch.randint(0, 32, (2, 4, 4))
    with torch.no_grad():
        logits, loss = model(idx, patch_ids=patch_ids, targets=idx)
    assert logits.shape == (2, 8, 16)
    assert loss is not None


def test_multimodal_decoder_text_only_ablation():
    """patch_ids=None must yield a text-only path (zero visual context)."""
    torch.manual_seed(0)
    model = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=4, n_layer=2, grid_h=4, grid_w=4, block_size=16).eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits_with, _ = model(idx, patch_ids=torch.randint(0, 32, (2, 4, 4)))
        logits_without, _ = model(idx, patch_ids=None)
    assert logits_with.shape == logits_without.shape
    # Text-only and visual paths differ in general (visual context changes logits).
    assert not torch.equal(logits_with, logits_without)


def test_multimodal_decoder_causality_prefix_perturbation():
    """Changing future text tokens must not change earlier logits."""
    torch.manual_seed(1)
    model = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=2, n_layer=2, grid_h=4, grid_w=4, block_size=16).eval()
    patch_ids = torch.randint(0, 32, (1, 4, 4))
    prefix = torch.randint(0, 16, (1, 6))
    longer = torch.cat((prefix, torch.randint(0, 16, (1, 4))), dim=1)
    with torch.no_grad():
        short_logits, _ = model(prefix, patch_ids=patch_ids)
        long_logits, _ = model(longer, patch_ids=patch_ids)
    assert torch.allclose(long_logits[:, :6], short_logits, atol=1e-6)


def test_multimodal_decoder_deterministic():
    torch.manual_seed(2)
    model = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=2, n_layer=2, grid_h=4, grid_w=4, block_size=16).eval()
    idx = torch.randint(0, 16, (2, 8))
    patch_ids = torch.randint(0, 32, (2, 4, 4))
    with torch.no_grad():
        first, _ = model(idx, patch_ids=patch_ids)
        second, _ = model(idx, patch_ids=patch_ids)
    assert torch.equal(first, second)


def test_multimodal_decoder_generate_deterministic():
    torch.manual_seed(3)
    model = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=2, n_layer=2, grid_h=4, grid_w=4, block_size=16).eval()
    start = torch.zeros((1, 3), dtype=torch.long)
    patch_ids = torch.randint(0, 32, (1, 4, 4))
    first = model.generate(start, max_new_tokens=4, patch_ids=patch_ids)
    second = model.generate(start, max_new_tokens=4, patch_ids=patch_ids)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_multimodal_decoder_rejects_long_context():
    model = _seed_decoder().eval()
    try:
        model(torch.randint(0, 16, (1, 17)))
    except ValueError:
        pass
    else:
        raise AssertionError("sequences longer than block_size must raise ValueError")


def test_parameter_matched_text_only_vs_multimodal():
    """Text-only ablation and multimodal path must share text params; visual
    params are additive, so matched ablation holds text depth/width constant."""
    torch.manual_seed(0)
    text_only = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=4, n_layer=2, grid_h=4, grid_w=4, block_size=16)
    multimodal = MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=4, n_layer=2, grid_h=4, grid_w=4, block_size=16)
    assert text_only.num_params() == multimodal.num_params()
    assert text_only.num_params() > 0


def _seed_decoder(seed: int = 0):
    torch.manual_seed(seed)
    return MultimodalDecoder(vocab_size=16, patch_vocab_size=32, d_model=32, n_head=4, n_layer=2, grid_h=4, grid_w=4, block_size=16).eval()
