"""A local CPU device-mesh abstraction for distributed training.

Provides rank/world_size bookkeeping and a deterministic process-group
simulation for data-parallel training on a single CPU machine. No network,
no GPU, no global installs — purely local and reproducible.
"""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class DeviceMesh:
    """A 1-D device mesh over local CPU "ranks".

    Attributes:
        world_size: number of ranks in the mesh (>= 1).
        rank: this process's rank in ``[0, world_size)``.
        local_rank: rank within the local node (== ``rank`` for a single-node
            mesh).
        device: torch device string, always ``"cpu"`` locally.
    """

    world_size: int
    rank: int
    local_rank: int
    device: str = "cpu"

    def __post_init__(self) -> None:
        if not isinstance(self.world_size, int) or self.world_size < 1:
            raise ValueError("world_size must be a positive integer")
        if not isinstance(self.rank, int) or not 0 <= self.rank < self.world_size:
            raise ValueError("rank must be an integer in [0, world_size)")
        if not isinstance(self.local_rank, int) or not 0 <= self.local_rank < self.world_size:
            raise ValueError("local_rank must be an integer in [0, world_size)")

    @property
    def is_first(self) -> bool:
        return self.rank == 0

    @property
    def is_last(self) -> bool:
        return self.rank == self.world_size - 1

    def barrier(self) -> None:
        """No-op barrier on a single-node CPU mesh (interface parity)."""
        return None


def mesh_from_env(default_world_size: int = 1) -> DeviceMesh:
    """Build a :class:`DeviceMesh` from torchrun-style environment variables.

    Reads ``WORLD_SIZE``, ``RANK`` and ``LOCAL_RANK``. Returns a single-process
    mesh (world_size=1) when the variables are unset.
    """
    world_size = int(os.environ.get("WORLD_SIZE", str(default_world_size)))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    return DeviceMesh(
        world_size=world_size, rank=rank, local_rank=local_rank, device="cpu"
    )
