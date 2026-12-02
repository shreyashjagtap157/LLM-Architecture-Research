"""Distributed training primitives for the lab.

CPU-local, deterministic, synthetic-only. No network, no GPU, no global
installs. Provides a device-mesh abstraction and data-parallel training with
deterministic gradient all-reduce and matched resource controls.
"""

from lab.distributed.data_parallel import data_parallel_train_step
from lab.distributed.device_mesh import DeviceMesh, mesh_from_env

__all__ = [
    "DeviceMesh",
    "mesh_from_env",
    "data_parallel_train_step",
]
