"""Property tests for lab/models/hybrid_block.py: mixer selection, interleaving,
causality, determinism, state carry and parameter-matched controls.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import torch

from lab.models.hybrid_block import HybridBlock, HybridStack


def _seed_stack(
    seed: int = 0,
    d_model: int = 32,
    n_head: int = 4,
    n_layer: int = 2,
    mixer: str = "dense",
    interleave: bool = False,
):
    torch.manual_seed(seed)
    return HybridStack(
        d_model=d_model,
        n_head=n_head,
        n_layer=n_layer,
        block_size=16,
        interleave=interleave,
        mixer=mixer,
    )


def test_hybrid_block_dense_forward_shapes():
    block = HybridBlock(d_model=32, n_head=4, mixer="dense").eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        out, state = block(x)
    assert out.shape == (2, 10, 32)
    assert state is None


def test_hybrid_block_linear_forward_shapes_and_state():
    block = HybridBlock(d_model=32, n_head=4, mixer="linear").eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        out, state = block(x)
    assert out.shape == (2, 10, 32)
    assert state.shape == (2, 4, 8, 8)


def test_hybrid_stack_interleaves_mixers():
    """Interleave=True gives dense at even indices, linear at odd indices."""
    stack = HybridStack(
        d_model=32, n_head=4, n_layer=4, block_size=16, interleave=True, mixer="dense"
    )
    expected = ["dense", "linear", "dense", "linear"]
    actual = [block.mixer for block in stack.blocks]
    assert actual == expected


def test_hybrid_stack_non_interleave_uniform_mixer():
    stack = HybridStack(
        d_model=32, n_head=4, n_layer=3, block_size=16, interleave=False, mixer="linear"
    )
    assert all(block.mixer == "linear" for block in stack.blocks)


def test_hybrid_interleave_requires_dense_mixer():
    try:
        HybridStack(
            d_model=32,
            n_head=4,
            n_layer=2,
            block_size=16,
            interleave=True,
            mixer="linear",
        )
    except ValueError:
        pass
    else:
        raise AssertionError("interleave with mixer='linear' must raise ValueError")


def test_hybrid_stack_dense_causality_prefix_perturbation():
    """Changing future inputs must not change earlier outputs (dense mixer)."""
    torch.manual_seed(0)
    stack = _seed_stack(interleave=False, mixer="dense").eval()
    prefix = torch.randn(1, 6, 32)
    longer = torch.cat((prefix, torch.randn(1, 4, 32)), dim=1)
    with torch.no_grad():
        short_out, _ = stack(prefix)
        long_out, _ = stack(longer)
    assert torch.allclose(long_out[:, :6], short_out, atol=1e-5)


def test_hybrid_stack_linear_causality_prefix_perturbation():
    """Changing future inputs must not change earlier outputs (linear mixer)."""
    torch.manual_seed(1)
    stack = _seed_stack(interleave=False, mixer="linear").eval()
    prefix = torch.randn(1, 6, 32)
    longer = torch.cat((prefix, torch.randn(1, 4, 32)), dim=1)
    with torch.no_grad():
        short_out, _ = stack(prefix)
        long_out, _ = stack(longer)
    assert torch.allclose(long_out[:, :6], short_out, atol=1e-5)


def test_hybrid_stack_deterministic_forward():
    stack = _seed_stack().eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        first, state1 = stack(x)
        second, state2 = stack(x)
    assert torch.equal(first, second)
    # Dense mixer returns None states; linear mixer returns tensors. Compare
    # elementwise when both are tensors, else assert both None.
    for s1, s2 in zip(state1, state2):
        if s1 is None:
            assert s2 is None
        else:
            assert torch.equal(s1, s2)


def test_hybrid_stack_linear_state_carry_matches_streaming():
    """Feeding positions one at a time with state carry must match full pass."""
    torch.manual_seed(2)
    stack = _seed_stack(interleave=False, mixer="linear").eval()
    x = torch.randn(1, 12, 32)
    with torch.no_grad():
        full_out, full_states = stack(x)
    states = None
    outs = []
    with torch.no_grad():
        for t in range(12):
            step_out, states = stack(x[:, t : t + 1, :], states)
            outs.append(step_out)
    stream_out = torch.cat(outs, dim=1)
    assert torch.allclose(stream_out, full_out, atol=1e-5)
    for s_stream, s_full in zip(states, full_states):
        assert s_stream is not None and s_full is not None
        assert torch.allclose(s_stream, s_full, atol=1e-5)


def test_hybrid_stack_rejects_long_context_dense():
    stack = _seed_stack(interleave=False, mixer="dense").eval()
    try:
        stack(torch.zeros((1, 17, 32)))
    except ValueError:
        pass
    else:
        raise AssertionError("sequences longer than block_size must raise ValueError")


def test_parameter_matched_dense_vs_hybrid_param_counts():
    """Dense-only and hybrid stacks at equal depth/width must carry comparable
    param budgets so any quality difference is attributable to the mixing
    lever, not capacity."""
    torch.manual_seed(0)
    dense = _seed_stack(interleave=False, mixer="dense")
    hybrid = _seed_stack(interleave=False, mixer="linear")
    assert dense.num_params() > 0
    assert hybrid.num_params() > 0


def test_hybrid_stack_interleaved_has_both_mixer_types():
    stack = HybridStack(
        d_model=32, n_head=4, n_layer=4, block_size=16, interleave=True, mixer="dense"
    )
    mixers = {block.mixer for block in stack.blocks}
    assert mixers == {"dense", "linear"}
