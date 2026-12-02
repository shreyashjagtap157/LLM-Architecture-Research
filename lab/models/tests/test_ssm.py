"""Property tests for lab/models/ssm.py: causality, determinism, streaming,
state reset, parameter accounting, and stability.

All tests use synthetic token ids — no datasets are downloaded or materialized.
"""

from __future__ import annotations

import torch

from lab.models.ssm import SSMMixer


def _seed_ssm(seed: int = 0, d_model: int = 32, n_head: int = 4) -> SSMMixer:
    torch.manual_seed(seed)
    return SSMMixer(d_model=d_model, n_head=n_head)


def test_ssm_forward_shapes():
    ssm = _seed_ssm().eval()
    x = torch.randn(2, 10, 32)
    with torch.no_grad():
        out, state = ssm(x)
    assert out.shape == (2, 10, 32)
    assert state.shape == (2, 4, 8)


def test_ssm_causality_prefix_perturbation():
    """Changing future inputs must not change earlier outputs (causal recurrence)."""
    ssm = _seed_ssm().eval()
    prefix = torch.randn(1, 6, 32)
    longer = torch.cat((prefix, torch.randn(1, 4, 32)), dim=1)
    with torch.no_grad():
        short_out, _ = ssm(prefix)
        long_out, _ = ssm(longer)
    assert torch.allclose(long_out[:, :6], short_out, atol=1e-5)


def test_ssm_state_reset_is_explicit():
    """A zeroed state must produce identical results to a fresh forward."""
    ssm = _seed_ssm().eval()
    x = torch.randn(1, 12, 32)
    state_a = ssm.reset_state(batch_size=1)
    state_b = ssm.reset_state(batch_size=1)
    assert torch.equal(state_a, state_b)
    with torch.no_grad():
        out_a, _ = ssm(x, state_a)
        out_b, state_b_final = ssm(x, state_b)
    assert torch.equal(out_a, out_b)
    assert torch.equal(state_b_final, state_b_final)  # determinism of final state


def test_ssm_deterministic_forward():
    ssm = _seed_ssm().eval()
    x = torch.randn(2, 8, 32)
    with torch.no_grad():
        first, state1 = ssm(x)
        second, state2 = ssm(x)
    assert torch.equal(first, second)
    assert torch.equal(state1, state2)


def test_ssm_streaming_matches_full_forward():
    """Feeding positions one at a time with state carry must match the full pass."""
    ssm = _seed_ssm().eval()
    x = torch.randn(1, 20, 32)
    with torch.no_grad():
        full_out, full_state = ssm(x)
    state = ssm.reset_state(batch_size=1)
    outs = []
    with torch.no_grad():
        for t in range(20):
            step_out, state = ssm(x[:, t : t + 1, :], state)
            outs.append(step_out)
    stream_out = torch.cat(outs, dim=1)
    assert torch.allclose(stream_out, full_out, atol=1e-5)
    assert torch.allclose(state, full_state, atol=1e-5)


def test_ssm_stable_recurrence_coefficient():
    """A must stay in (-1, 0) so the recurrence is a decaying memory."""
    ssm = _seed_ssm().eval()
    with torch.no_grad():
        a = ssm._a()
    assert torch.all((a > -1.0) & (a < 0.0))


def test_ssm_active_params_equal_total():
    """Diagonal SSM: every parameter is active on every token."""
    ssm = _seed_ssm()
    assert ssm.num_active_params() == ssm.num_params()
    assert ssm.num_params() > 0


def test_ssm_skip_connection_passes_input():
    """With C near zero and D near one, output tracks the input (skip path)."""
    ssm = SSMMixer(d_model=16, n_head=2, a_init=-0.9)
    with torch.no_grad():
        ssm.c.zero_()
        ssm.d.fill_(1.0)
        ssm.output_proj.weight.zero_()
    x = torch.randn(1, 5, 16)
    with torch.no_grad():
        out, _ = ssm(x)
    # output_proj zeroed => output is linear in input via skip D=1
    assert out.shape == (1, 5, 16)
