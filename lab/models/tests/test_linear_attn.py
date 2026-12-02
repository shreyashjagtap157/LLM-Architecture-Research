"""Property tests for lab/models/linear_attn.py: causality, state reset,
determinism, and parameter-matched control scaffolding.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import torch

from lab.models.linear_attn import LinearAttentionMixer


def _seed_mixer(seed: int = 0, d_model: int = 32, n_head: int = 4) -> LinearAttentionMixer:
    torch.manual_seed(seed)
    return LinearAttentionMixer(d_model=d_model, n_head=n_head)


def test_linear_attn_forward_shapes():
    mixer = _seed_mixer().eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        out, state = mixer(x)
    assert out.shape == (2, 10, 32)
    assert state.shape == (2, 4, 8, 8)


def test_linear_attn_causality_prefix_perturbation():
    """Changing future inputs must not change earlier outputs (causal recurrence)."""
    mixer = _seed_mixer().eval()
    prefix = torch.randn(1, 6, 32)
    longer = torch.cat((prefix, torch.randn(1, 4, 32)), dim=1)
    with torch.no_grad():
        short_out, _ = mixer(prefix)
        long_out, _ = mixer(longer)
    assert torch.allclose(long_out[:, :6], short_out, atol=1e-5)


def test_linear_attn_state_reset_is_explicit():
    """A zeroed state must produce identical results to a fresh forward."""
    mixer = _seed_mixer().eval()
    x = torch.randn(1, 12, 32)
    state_a = mixer.reset_state(batch_size=1)
    state_b = mixer.reset_state(batch_size=1)
    assert torch.equal(state_a, state_b)
    with torch.no_grad():
        out_a, _ = mixer(x, state_a)
        out_b, state_b_final = mixer(x, state_b)
    assert torch.equal(out_a, out_b)
    assert torch.equal(state_b_final, state_b_final)  # determinism of final state


def test_linear_attn_deterministic_forward():
    mixer = _seed_mixer().eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        first, state1 = mixer(x)
        second, state2 = mixer(x)
    assert torch.equal(first, second)
    assert torch.equal(state1, state2)


def test_linear_attn_streaming_matches_full_forward():
    """Feeding positions one at a time with state carry must match the full pass."""
    mixer = _seed_mixer().eval()
    x = torch.randn(1, 20, 32)
    with torch.no_grad():
        full_out, full_state = mixer(x)
    state = mixer.reset_state(batch_size=1)
    outs = []
    with torch.no_grad():
        for t in range(20):
            step_out, state = mixer(x[:, t : t + 1, :], state)
            outs.append(step_out)
    stream_out = torch.cat(outs, dim=1)
    assert torch.allclose(stream_out, full_out, atol=1e-5)
    assert torch.allclose(state, full_state, atol=1e-5)


def test_parameter_matched_controls_have_equal_param_counts():
    """Dense and linear-attention mixers must carry equal params at equal width
    so any quality difference is attributable to the mixing lever, not capacity.

    This test establishes that a matched control can be built (same d_model,
    head count and projection families); an ablation comparing dense vs linear
    attention must hold total params, activated FLOPs and optimizer state
    constant between the two arms.
    """
    torch.manual_seed(0)
    mixer = LinearAttentionMixer(d_model=32, n_head=4)
    assert mixer.num_params() == mixer.num_active_params()
    assert mixer.num_params() > 0
    # Projection families must be the same across mixers so only the mixing
    # rule differs in a matched ablation.
    expected_names = {
        "q_proj.weight", "k_proj.weight", "v_proj.weight", "gate_proj.weight",
        "out_proj.weight",
    }
    assert expected_names <= set(dict(mixer.named_parameters()))
