"""Property tests for lab/distributed: device mesh and data-parallel training.

All tests use synthetic in-memory corpora and CPU-only torch — no downloads,
no network, no global installs.
"""

from __future__ import annotations

import torch

from lab.distributed.data_parallel import (
    data_parallel_train_step,
    global_token_count,
    shard_token_counts,
    verify_gradient_equivalence,
)
from lab.distributed.device_mesh import DeviceMesh, mesh_from_env
from lab.models.dense import DenseDecoder


def _model() -> DenseDecoder:
    return DenseDecoder(vocab_size=16, block_size=8, n_layer=2, n_head=2, d_model=32, dropout=0.0)


def _batch(batch_size: int = 8, block_size: int = 8, seed: int = 0):
    torch.manual_seed(seed)
    x = torch.randint(0, 16, (batch_size, block_size))
    y = torch.randint(0, 16, (batch_size, block_size))
    return x, y


def _mesh(world_size: int, rank: int = 0) -> DeviceMesh:
    return DeviceMesh(world_size=world_size, rank=rank, local_rank=rank)


# -- device mesh -----------------------------------------------------------

def test_device_mesh_validation():
    mesh = DeviceMesh(world_size=4, rank=2, local_rank=2)
    assert mesh.world_size == 4
    assert mesh.rank == 2
    assert mesh.device == "cpu"
    assert mesh.is_first is False
    assert mesh.is_last is False

    first = DeviceMesh(world_size=4, rank=0, local_rank=0)
    assert first.is_first is True
    assert first.is_last is False

    last = DeviceMesh(world_size=4, rank=3, local_rank=3)
    assert last.is_first is False
    assert last.is_last is True

    single = DeviceMesh(world_size=1, rank=0, local_rank=0)
    assert single.is_first is True and single.is_last is True

    for bad in [
        lambda: DeviceMesh(world_size=0, rank=0, local_rank=0),
        lambda: DeviceMesh(world_size=4, rank=4, local_rank=0),
        lambda: DeviceMesh(world_size=4, rank=0, local_rank=4),
    ]:
        try:
            bad()
        except ValueError:
            pass
        else:
            raise AssertionError("invalid mesh parameters must raise ValueError")

    mesh.barrier()  # no-op


def test_mesh_from_env_defaults(monkeypatch):
    monkeypatch.delenv("WORLD_SIZE", raising=False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    mesh = mesh_from_env()
    assert mesh == DeviceMesh(world_size=1, rank=0, local_rank=0)

    monkeypatch.setenv("WORLD_SIZE", "3")
    monkeypatch.setenv("RANK", "1")
    monkeypatch.setenv("LOCAL_RANK", "1")
    mesh = mesh_from_env()
    assert mesh == DeviceMesh(world_size=3, rank=1, local_rank=1)


# -- data parallel ---------------------------------------------------------

def test_data_parallel_train_step_returns_diagnostics():
    mesh = _mesh(world_size=2)
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x, y = _batch(batch_size=8, seed=1)
    result = data_parallel_train_step(model, opt, x, y, mesh)
    assert "loss" in result and result["loss"] > 0
    assert result["world_size"] == 2
    assert len(result["per_rank_losses"]) == 2
    assert all(l > 0 for l in result["per_rank_losses"])
    assert "grad_norm" in result


def test_data_parallel_gradient_equivalence_single_process():
    """DP step must produce identical weights to a single-process full-batch step."""
    x, y = _batch(batch_size=8, seed=2)
    mesh = _mesh(world_size=4)
    result = verify_gradient_equivalence(_model, x, y, mesh, seed=7)
    assert result["equivalent"] is True
    assert result["max_weight_diff"] < result["tolerance"]


def test_data_parallel_world_size_one_matches_single_process():
    """world_size=1 DP step == single-process backward on the full batch."""
    x, y = _batch(batch_size=8, seed=3)
    mesh = _mesh(world_size=1)

    torch.manual_seed(11)
    model_dp = _model()
    torch.manual_seed(11)
    model_sp = _model()

    opt_dp = torch.optim.AdamW(model_dp.parameters(), lr=3e-3)
    opt_sp = torch.optim.AdamW(model_sp.parameters(), lr=3e-3)

    data_parallel_train_step(model_dp, opt_dp, x, y, mesh)

    opt_sp.zero_grad(set_to_none=True)
    _, loss_sp = model_sp(x, y)
    loss_sp.backward()
    torch.nn.utils.clip_grad_norm_(model_sp.parameters(), 1.0)
    opt_sp.step()

    dp_state = model_dp.state_dict()
    sp_state = model_sp.state_dict()
    for key in sp_state:
        assert torch.equal(dp_state[key], sp_state[key])


def test_data_parallel_deterministic_same_result():
    """Same model, batch and mesh → same weights after a DP step."""
    x, y = _batch(batch_size=8, seed=4)
    mesh = _mesh(world_size=2)

    def run():
        torch.manual_seed(123)
        model = _model()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        data_parallel_train_step(model, opt, x, y, mesh)
        return {k: v.clone() for k, v in model.state_dict().items()}

    a = run()
    b = run()
    for key in a:
        assert torch.equal(a[key], b[key])


def test_shard_token_counts_invariant_to_world_size():
    batch_size, block_size = 16, 8
    total = global_token_count(batch_size, block_size, 1)
    for world_size in (1, 2, 4, 8):
        counts = shard_token_counts(batch_size, block_size, world_size)
        assert sum(counts) == total
        assert sum(counts) == batch_size * block_size
        assert all(c > 0 for c in counts)
        assert len(counts) == world_size


def test_batch_smaller_than_world_size_raises():
    mesh = _mesh(world_size=8)
    model = _model()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    x, y = _batch(batch_size=4, seed=5)  # 4 rows < 8 ranks
    try:
        data_parallel_train_step(model, opt, x, y, mesh)
    except ValueError:
        pass
    else:
        raise AssertionError("batch smaller than world size must raise ValueError")
