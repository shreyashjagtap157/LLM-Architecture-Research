"""Data-parallel training with deterministic gradient all-reduce.

Splits a micro-batch across mesh ranks, computes per-rank gradients on local
shards, then averages gradients across ranks (all-reduce simulation) before the
optimizer step. All ranks apply the same averaged gradient, so weights stay in
sync.

Resource controls keep total tokens per step identical to a single-process run
with the same batch size (matched-resource control): every rank processes
``batch_size // world_size`` rows, so the global token count is unchanged.

This is a single-process CPU simulation: all ranks share one model instance and
gradients are accumulated rank-by-rank in deterministic order, so the result is
bitwise reproducible for the same model, batch and seed.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import torch
import torch.nn as nn

from lab.train.run import _batch


def _split_batch(
    x: torch.Tensor,
    y: torch.Tensor,
    world_size: int,
    rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a batch evenly across ranks by contiguous rows (last rank takes remainder)."""
    n = x.shape[0]
    if n < world_size:
        raise ValueError(f"batch size {n} is smaller than world size {world_size}")
    base, extra = divmod(n, world_size)
    start = rank * base + min(rank, extra)
    end = start + base + (1 if rank < extra else 0)
    return x[start:end], y[start:end]


def data_parallel_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    mesh,
    *,
    grad_clip: float = 1.0,
) -> Dict[str, Any]:
    """One data-parallel training step.

    Splits ``(x, y)`` across ``mesh.world_size`` ranks, computes per-rank
    gradients on each shard, averages them (all-reduce), clips and steps the
    optimizer. Returns the averaged loss and per-rank diagnostics.

    Args:
        model: shared model (all ranks apply the same averaged gradient).
        optimizer: optimizer stepped once with the averaged gradient.
        x: full input batch ``[batch, block]``.
        y: full target batch ``[batch, block]``.
        mesh: device mesh providing world_size/rank.
        grad_clip: max gradient norm for clipping.

    Returns:
        Dict with ``loss`` (mean of per-rank mean losses), ``per_rank_losses``
        and ``world_size``.
    """
    if x.shape[0] != y.shape[0]:
        raise ValueError("x and y must have the same batch dimension")

    optimizer.zero_grad(set_to_none=True)

    per_rank_losses: List[float] = []
    for rank in range(mesh.world_size):
        x_shard, y_shard = _split_batch(x, y, mesh.world_size, rank)
        _, loss = model(x_shard, y_shard)
        loss.backward()  # accumulates into .grad across ranks
        per_rank_losses.append(float(loss.item()))

    # All-reduce average: divide the accumulated sum by world_size.
    with torch.no_grad():
        for param in model.parameters():
            if param.grad is not None:
                param.grad.div_(mesh.world_size)

    total_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    avg_loss = sum(per_rank_losses) / len(per_rank_losses) if per_rank_losses else 0.0
    return {
        "loss": float(avg_loss),
        "per_rank_losses": per_rank_losses,
        "world_size": int(mesh.world_size),
        "grad_norm": float(total_norm) if total_norm is not None else 0.0,
    }


def global_token_count(batch_size: int, block_size: int, world_size: int) -> int:
    """Total tokens processed per step, invariant to world size (matched control).

    Each rank handles ``batch_size // world_size`` rows (plus remainder on the
    last rank), so the global token count is always ``batch_size * block_size``.
    """
    return int(batch_size) * int(block_size)


def shard_token_counts(
    batch_size: int, block_size: int, world_size: int
) -> List[int]:
    """Per-rank token counts for an even split (last rank may take the remainder)."""
    counts: List[int] = []
    base, extra = divmod(batch_size, world_size)
    for rank in range(world_size):
        rows = base + (1 if rank < extra else 0)
        counts.append(rows * int(block_size))
    return counts


def verify_gradient_equivalence(
    model_factory,
    x: torch.Tensor,
    y: torch.Tensor,
    mesh,
    *,
    seed: int = 0,
    grad_clip: float = 1.0,
    lr: float = 3e-3,
    weight_decay: float = 0.01,
    tolerance: float = 1e-5,
) -> Dict[str, Any]:
    """Verify data-parallel gradient == single-process gradient on the full batch.

    Runs one step on a fresh model via data parallel (all ranks) and one step on
    an identically-initialized fresh model via a single-process backward on the
    full batch, then compares the resulting weight tensors.

    Because floating-point addition is non-associative, DP (mean of per-shard
    means) and single-process (mean over the full batch) agree to within a small
    tolerance rather than bit-for-bit.

    Returns a dict with ``equivalent`` (bool within tolerance) and
    ``max_weight_diff``.
    """
    import copy

    torch.manual_seed(seed)
    model_dp = model_factory()
    torch.manual_seed(seed)
    model_sp = model_factory()

    # Ensure identical starting weights.
    sp_state = copy.deepcopy(model_sp.state_dict())
    model_dp.load_state_dict(sp_state)

    opt_dp = torch.optim.AdamW(model_dp.parameters(), lr=lr, weight_decay=weight_decay)
    opt_sp = torch.optim.AdamW(model_sp.parameters(), lr=lr, weight_decay=weight_decay)

    # Data parallel step.
    data_parallel_train_step(model_dp, opt_dp, x, y, mesh, grad_clip=grad_clip)

    # Single-process step on the full batch.
    opt_sp.zero_grad(set_to_none=True)
    _, loss_sp = model_sp(x, y)
    loss_sp.backward()
    torch.nn.utils.clip_grad_norm_(model_sp.parameters(), grad_clip)
    opt_sp.step()

    dp_state = model_dp.state_dict()
    sp_state = model_sp.state_dict()
    max_diff = 0.0
    for key in sp_state:
        diff = (dp_state[key].double() - sp_state[key].double()).abs().max().item()
        max_diff = max(max_diff, diff)

    return {
        "equivalent": max_diff < tolerance,
        "max_weight_diff": float(max_diff),
        "dp_loss": None,
        "sp_loss": float(loss_sp.item()),
        "tolerance": tolerance,
    }
