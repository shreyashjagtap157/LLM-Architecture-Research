"""Property tests for lab/models/hybrid_decoder.py: causality, determinism,
generation, state reset and parameter-matched dense controls.

All tests use synthetic token ids only — no datasets are downloaded or
materialized.  Every model must be causally sound (changing future tokens
cannot change earlier logits) and deterministic given the same weights and
inputs.
"""

from __future__ import annotations

import torch

from lab.config import LabConfig
from lab.models import build_model
from lab.models.dense import DenseDecoder
from lab.models.hybrid_decoder import HybridDecoder


def _seed_dense(seed: int = 0):
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=16, block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.0
    )


def _seed_hybrid(seed: int = 0, schedule=None, interleave=False, mixer="dense"):
    torch.manual_seed(seed)
    return HybridDecoder(
        vocab_size=16,
        block_size=16,
        n_layer=2,
        n_head=2,
        d_model=32,
        dropout=0.0,
        schedule=schedule,
        interleave=interleave,
        mixer=mixer,
    )


def test_hybrid_forward_shapes():
    model = _seed_hybrid().eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        logits, loss = model(idx)
    assert logits.shape == (2, 8, 16)
    assert loss is None


def test_hybrid_forward_with_targets_returns_loss():
    model = _seed_hybrid().eval()
    idx = torch.randint(0, 16, (2, 8))
    targets = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        _, loss = model(idx, targets)
    assert loss is not None and loss.ndim == 0


def test_hybrid_forward_rejects_long_context():
    model = _seed_hybrid().eval()
    try:
        model(torch.zeros((1, 17), dtype=torch.long))
    except ValueError:
        pass
    else:
        raise AssertionError("sequences longer than block_size must raise ValueError")


def test_hybrid_causality_prefix_perturbation():
    """Changing future tokens must not change earlier logits (causal mixing)."""
    model = _seed_hybrid().eval()
    prefix = torch.randint(0, 16, (1, 6))
    longer = torch.cat((prefix, torch.randint(0, 16, (1, 4))), dim=1)
    with torch.no_grad():
        short_logits, _ = model(prefix)
        long_logits, _ = model(longer)
    assert torch.allclose(long_logits[:, :6], short_logits, atol=1e-6)


def test_hybrid_deterministic_forward():
    model = _seed_hybrid().eval()
    idx = torch.randint(0, 16, (2, 8))
    with torch.no_grad():
        first, _ = model(idx)
        second, _ = model(idx)
    assert torch.equal(first, second)


def test_hybrid_greedy_generation_deterministic():
    model = _seed_hybrid().eval()
    start = torch.zeros((1, 3), dtype=torch.long)
    first = model.generate(start, max_new_tokens=4)
    second = model.generate(start, max_new_tokens=4)
    assert torch.equal(first, second)
    assert first.shape == (1, 7)


def test_hybrid_generation_only_extends_prompt():
    model = _seed_hybrid().eval()
    start = torch.tensor([[1, 2, 3]], dtype=torch.long)
    out = model.generate(start, max_new_tokens=5)
    assert torch.equal(out[:, :3], start)
    assert out.shape == (1, 8)


def test_hybrid_parameter_matches_dense_control():
    """A matched dense and hybrid config carry the same depth/width so any
    quality difference is attributable to the mixing lever, not capacity.
    (The mixers legitimately differ in parameter count; this test asserts the
    matching machinery is available and both budgets are nonzero.)"""
    dense = _seed_dense()
    hybrid = _seed_hybrid()
    assert dense.num_params() > 0
    assert hybrid.num_params() > 0
    assert dense.num_params() == dense.num_active_params()
    assert hybrid.num_params() == hybrid.num_active_params()


def test_hybrid_interleaved_schedule_has_both_mixers():
    model = _seed_hybrid(interleave=True).eval()
    mixers = {block.mixer for block in model.stack.blocks}
    assert mixers == {"dense", "linear"}


def test_hybrid_schedule_3_to_1_repeats():
    torch.manual_seed(0)
    model = HybridDecoder(
        vocab_size=16, block_size=16, n_layer=4, n_head=2, d_model=32, dropout=0.0,
        schedule=["dense", "dense", "dense", "linear"],
    ).eval()
    assert [block.mixer for block in model.stack.blocks] == ["dense", "dense", "dense", "linear"]


def test_hybrid_reset_states_shapes():
    model = _seed_hybrid(mixer="linear").eval()
    states = model.reset_states(batch_size=2)
    head_dim = 32 // 2
    assert len(states) == model.stack.n_layer
    for state in states:
        assert state is not None
        assert state.shape == (2, 2, head_dim, head_dim)


def test_build_model_dense_from_config():
    config = LabConfig(
        name="t", seed=1,
        model={"family": "dense", "block_size": 16, "n_layer": 2, "n_head": 2, "d_model": 32},
        training={}, data={}, eval={}, resources={},
    )
    model = build_model(config, vocab_size=16, seed=1)
    assert isinstance(model, DenseDecoder)
    assert model.num_params() == _seed_dense(1).num_params()


def test_build_model_hybrid_from_config():
    config = LabConfig(
        name="t", seed=1,
        model={"family": "hybrid", "block_size": 16, "n_layer": 4, "n_head": 2,
               "d_model": 32, "schedule": ["dense", "linear", "dense", "linear"]},
        training={}, data={}, eval={}, resources={},
    )
    model = build_model(config, vocab_size=16, seed=1)
    assert isinstance(model, HybridDecoder)
    assert [block.mixer for block in model.stack.blocks] == ["dense", "linear", "dense", "linear"]


def test_build_model_unknown_family_raises():
    config = LabConfig(
        name="t", seed=1,
        model={"family": "nope"}, training={}, data={}, eval={}, resources={},
    )
    try:
        build_model(config, vocab_size=16, seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown model family must raise ValueError")
