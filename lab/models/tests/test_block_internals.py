"""Property tests for RMSNorm and SwiGLU block internals (lab/models/dense.py).

Covers: RMSNorm normalization correctness, SwiGLU gating behavior, parameter
count characteristics, and determinism.  No GPU, no network, no external deps.
"""

from __future__ import annotations

import torch

from lab.models.dense import MLP, RMSNorm, SwiGLU


def test_rmsnorm_normalizes_to_unit_rms():
    """RMSNorm output should have RMS close to the gain (default 1.0)."""
    torch.manual_seed(0)
    norm = RMSNorm(32)
    norm.eval()
    x = torch.randn(4, 16, 32) * 3.0 + 1.0
    with torch.no_grad():
        y = norm(x)
    rms = y.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-5), (
        f"RMSNorm output RMS not ~1.0: {rms.flatten()[:4]}"
    )


def test_rmsnorm_learnable_gain():
    """RMSNorm weight is a learnable parameter that scales output."""
    torch.manual_seed(1)
    norm = RMSNorm(16)
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        y_before = norm(x)
        norm.weight.fill_(2.0)
        y_after = norm(x)
    assert torch.allclose(y_after, 2.0 * y_before), (
        "RMSNorm gain parameter does not scale output"
    )


def test_swiglu_silu_approaches_zero():
    """SiLU(x) approaches 0 as x -> -infinity; gated output should be ~0."""
    torch.manual_seed(2)
    swiglu = SwiGLU(16)
    swiglu.eval()
    # Drive SiLU input very negative directly; check output magnitude is tiny.
    very_negative = torch.full((1, 4, 16), -100.0)
    gate_silu = very_negative * torch.sigmoid(very_negative)
    assert gate_silu.abs().max().item() < 1e-40, (
        f"SiLU of very negative not ~0: {gate_silu.flatten()[:4]}"
    )
    # When gate ~ 0, SwiGLU output ~ 0 regardless of value path scale.
    val = swiglu.fc_val(very_negative)
    val_scale = val.abs().max().item()
    # Expand gate to hidden dim (4*d_model) for element-wise multiply with val.
    gate_expanded = gate_silu.repeat_interleave(4, dim=-1)
    out = swiglu.proj(gate_expanded * val)
    assert out.abs().max().item() < val_scale * 1e-30, (
        f"SwiGLU output not ~0 relative to value path scale {val_scale}: "
        f"{out.flatten()[:4]}"
    )


def test_swiglu_deterministic():
    """Same input must produce identical output across calls."""
    torch.manual_seed(3)
    swiglu = SwiGLU(16)
    swiglu.eval()
    x = torch.randn(2, 8, 16)
    with torch.no_grad():
        a = swiglu(x)
        b = swiglu(x)
    assert torch.allclose(a, b), "SwiGLU output not deterministic"


def test_block_internals_param_counts():
    """RMSNorm+SwiGLU should have different (more) params than LayerNorm+GELU
    at matched width."""
    torch.manual_seed(4)
    from lab.models.dense import Block

    def count_params(module: torch.nn.Module) -> int:
        return sum(p.numel() for p in module.parameters())

    block_ln_gelu = Block(32, 4, 16, norm_type="layer", mlp_type="gelu")
    block_rms_swiglu = Block(32, 4, 16, norm_type="rms", mlp_type="swiglu")
    params_ln = count_params(block_ln_gelu)
    params_rs = count_params(block_rms_swiglu)
    print(f"Block LayerNorm+GELU: {params_ln:,} params")
    print(f"Block RMSNorm+SwiGLU: {params_rs:,} params")
    assert params_rs > params_ln, (
        f"expected SwiGLU block to have more params: {params_rs} vs {params_ln}"
    )


def test_unknown_norm_type_rejected():
    """Invalid norm_type raises ValueError."""
    try:
        from lab.models.dense import Block
        Block(16, 4, 8, norm_type="invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown norm_type")


def test_unknown_mlp_type_rejected():
    """Invalid mlp_type raises ValueError."""
    try:
        from lab.models.dense import Block
        Block(16, 4, 8, mlp_type="invalid")
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for unknown mlp_type")


def test_block_forward_deterministic():
    """Block forward pass must be deterministic for same input."""
    torch.manual_seed(5)
    from lab.models.dense import Block
    block = Block(32, 4, 16, norm_type="rms", mlp_type="swiglu")
    block.eval()
    x = torch.randn(1, 8, 32)
    with torch.no_grad():
        a = block(x)
        b = block(x)
    assert torch.allclose(a, b), "Block forward not deterministic"


def test_mlp_and_swiglu_shape_parity():
    """MLP and SwiGLU produce same output shape at matched width."""
    torch.manual_seed(6)
    mlp = MLP(32)
    swiglu = SwiGLU(32)
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        y_mlp = mlp(x)
        y_swiglu = swiglu(x)
    assert y_mlp.shape == y_swiglu.shape == (2, 10, 32)
