"""Resource limits for local training/evaluation to prevent system overload.

Applies conservative caps so GPU/CPU work never starves the host machine:
- Torch thread count (CPU math)
- Inter-op thread count (CPU parallelism)
- Process CPU affinity (Windows only)
- Process priority class (Windows only)
- CUDA memory fraction (GPU VRAM cap)
- Host RAM guard (best-effort, checked before allocating large tensors)

Import and call ``apply_limits()`` at the top of any training/evaluation script.
"""

from __future__ import annotations

import os
import sys
from typing import Optional

# --- conservative defaults (override via env vars) ---------------------------

MAX_TORCH_THREADS = int(os.environ.get("LAB_MAX_TORCH_THREADS", "2"))
MAX_INTEROP_THREADS = int(os.environ.get("LAB_MAX_INTEROP_THREADS", "1"))
MAX_CPU_CORES = int(os.environ.get("LAB_MAX_CPU_CORES", "2"))
GPU_MEMORY_FRACTION = float(os.environ.get("LAB_GPU_MEMORY_FRACTION", "0.75"))  # 75% of VRAM
MAX_HOST_RAM_GB = float(os.environ.get("LAB_MAX_HOST_RAM_GB", "6.0"))
CPU_PRIORITY_BELOW_NORMAL = 0x00004000


def apply_limits() -> dict:
    """Apply all resource limits. Returns a dict of what was set."""
    applied: dict[str, str | int | float | bool] = {}

    # --- torch CPU thread limits -------------------------------------------
    import torch

    try:
        torch.set_num_threads(MAX_TORCH_THREADS)
        applied["torch_threads"] = MAX_TORCH_THREADS
    except RuntimeError:
        applied["torch_threads"] = "already_initialized"

    try:
        torch.set_num_interop_threads(MAX_INTEROP_THREADS)
        applied["torch_interop_threads"] = MAX_INTEROP_THREADS
    except RuntimeError:
        applied["torch_interop_threads"] = "already_initialized"

    # --- CUDA memory fraction ----------------------------------------------
    if torch.cuda.is_available():
        try:
            torch.cuda.set_per_process_memory_fraction(GPU_MEMORY_FRACTION)
            applied["cuda_memory_fraction"] = GPU_MEMORY_FRACTION
        except (RuntimeError, AttributeError):
            applied["cuda_memory_fraction"] = "not_settable"
        total_vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
        applied["cuda_total_vram_gb"] = round(total_vram, 2)

    # --- Windows process affinity + priority -------------------------------
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
        kernel32.SetProcessAffinityMask.restype = wintypes.BOOL
        kernel32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        kernel32.SetPriorityClass.restype = wintypes.BOOL

        handle = kernel32.GetCurrentProcess()
        mask = (1 << MAX_CPU_CORES) - 1
        if kernel32.SetProcessAffinityMask(handle, ctypes.c_size_t(mask)):
            applied["cpu_affinity_cores"] = MAX_CPU_CORES
        else:
            applied["cpu_affinity_cores"] = "failed"

        if kernel32.SetPriorityClass(handle, CPU_PRIORITY_BELOW_NORMAL):
            applied["cpu_priority"] = "below_normal"
        else:
            applied["cpu_priority"] = "failed"

    # --- env var hints for child processes ---------------------------------
    os.environ["OMP_NUM_THREADS"] = str(MAX_TORCH_THREADS)
    os.environ["MKL_NUM_THREADS"] = str(MAX_TORCH_THREADS)
    os.environ["NUMEXPR_NUM_THREADS"] = str(MAX_TORCH_THREADS)
    os.environ["LAB_TORCH_THREADS"] = str(MAX_TORCH_THREADS)

    return applied


def check_host_ram_gb() -> float:
    """Return current host RAM usage in GB (best-effort)."""
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        kernel32 = ctypes.WinDLL("kernel32")
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi = ctypes.WinDLL("psapi")
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        if psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
        ):
            return counters.WorkingSetSize / 1024**3
    else:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2

    return -1.0


def guard_host_ram(max_gb: float = MAX_HOST_RAM_GB) -> None:
    """Raise if current host RAM exceeds max_gb."""
    current = check_host_ram_gb()
    if current >= 0 and current > max_gb:
        raise RuntimeError(
            f"Host RAM {current:.1f} GB exceeds limit {max_gb} GB — aborting "
            f"to protect the system"
        )
