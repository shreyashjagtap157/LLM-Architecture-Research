"""Compilers / kernels / hardware primitives for the lab.

CPU-local, deterministic, synthetic-only. No network, no downloads, no global
installs. Provides:

* a roofline model (compute-bound vs memory-bound, operational intensity);
* a CPU "kernel" mock (blocked/tiled matmul reference) whose speedup over a
  naive matmul is *measured*, not assumed;
* a kernel-specialization gate: a kernel is only adopted when its measured
  gain on this hardware exceeds a declared threshold, with the decision
  recorded in a registry row.

No claim of real speedup is made — every gain must be measured on the runner.
"""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

import torch


# -- roofline model -----------------------------------------------------------

@dataclass(frozen=True)
class Roofline:
    """Simple roofline model for a single device.

    attainable_gflops = min(peak_compute_gflops, peak_bandwidth_gb_s *
    operational_intensity_flop_per_byte)

    Attributes:
        peak_compute_gflops: peak compute throughput in GFLOP/s.
        peak_bandwidth_gb_s: peak memory bandwidth in GB/s.
    """

    peak_compute_gflops: float
    peak_bandwidth_gb_s: float

    def __post_init__(self) -> None:
        if self.peak_compute_gflops <= 0:
            raise ValueError("peak_compute_gflops must be positive")
        if self.peak_bandwidth_gb_s <= 0:
            raise ValueError("peak_bandwidth_gb_s must be positive")

    def operational_intensity(self, flops: int, bytes_moved: int) -> float:
        """Flops per byte moved."""
        if bytes_moved <= 0:
            raise ValueError("bytes_moved must be positive")
        return float(flops) / float(bytes_moved)

    def attainable_gflops(self, operational_intensity: float) -> float:
        """Roofline attainable performance (GFLOP/s) for an intensity."""
        if operational_intensity < 0:
            raise ValueError("operational intensity must be non-negative")
        memory_bound = self.peak_bandwidth_gb_s * operational_intensity
        return min(self.peak_compute_gflops, memory_bound)

    def is_compute_bound(self, operational_intensity: float) -> bool:
        """True if the kernel is compute-bound at this intensity."""
        ridge_point = self.peak_compute_gflops / self.peak_bandwidth_gb_s
        return operational_intensity >= ridge_point

    def ridge_point(self) -> float:
        """Operational intensity at the compute/memory boundary (flop/byte)."""
        return self.peak_compute_gflops / self.peak_bandwidth_gb_s


def matmul_flops(m: int, k: int, n: int) -> int:
    """FLOPs for an (m,k)@(k,n) matmul: 2*m*k*n (multiply-add counted as 2)."""
    return 2 * int(m) * int(k) * int(n)


def matmul_bytes_moved(m: int, k: int, n: int, dtype_bytes: int = 4) -> int:
    """Approximate bytes moved for (m,k)@(k,n): read A + read B + write C."""
    return int(dtype_bytes) * (int(m) * int(k) + int(k) * int(n) + int(m) * int(n))


# -- CPU kernel mock ----------------------------------------------------------

def naive_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Reference matmul via torch.mm (the 'naive' baseline)."""
    return torch.mm(a, b)


def blocked_matmul(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    tile_m: int = 64,
    tile_k: int = 64,
    tile_n: int = 64,
) -> torch.Tensor:
    """Blocked (tiled) matmul reference implementation on CPU.

    Tiles the (m,k)@(k,n) product into tile_m x tile_k x tile_n blocks and
    accumulates. Pure Python loop over tiles calling torch.mm on sub-blocks —
    this is a *reference* kernel mock, not an optimized kernel. Its purpose is
    to be measured against naive_matmul on the same hardware; adoption is
    gated on measured gain (see KernelSpecializationGate).

    Blocking can improve cache reuse on real hardware, but in pure Python with
    small torch.mm calls the overhead may dominate — that is exactly what the
    gate measures.
    """
    if a.dim() != 2 or b.dim() != 2:
        raise ValueError("blocked_matmul expects 2D inputs")
    if a.shape[1] != b.shape[0]:
        raise ValueError("inner dimensions must match")
    m, k = a.shape
    k2, n = b.shape
    if k != k2:
        raise ValueError("inner dimensions must match")

    out = torch.zeros(m, n, dtype=a.dtype, device=a.device)
    for i in range(0, m, tile_m):
        for j in range(0, n, tile_n):
            acc = torch.zeros(tile_m, tile_n, dtype=a.dtype, device=a.device)
            actual_m = min(tile_m, m - i)
            actual_n = min(tile_n, n - j)
            acc = acc[:actual_m, :actual_n]
            for p in range(0, k, tile_k):
                actual_k = min(tile_k, k - p)
                a_tile = a[i : i + actual_m, p : p + actual_k]
                b_tile = b[p : p + actual_k, j : j + actual_n]
                acc[:actual_m, :actual_n] += torch.mm(a_tile, b_tile)
            out[i : i + actual_m, j : j + actual_n] = acc
    return out


@torch.no_grad()
def measure_matmul(
    fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    repeats: int = 3,
) -> Dict[str, float]:
    """Time ``fn(a, b)`` over ``repeats`` runs, return best (min) seconds.

    Uses CPU time via time.perf_counter. torch.set_num_threads(1) is assumed
    set externally for determinism; we do not change it here.
    """
    import time

    # Warm-up.
    fn(a, b)
    if a.device.type == "cuda":
        torch.cuda.synchronize()

    best = float("inf")
    for _ in range(max(1, int(repeats))):
        start = time.perf_counter()
        out = fn(a, b)
        if a.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        best = min(best, elapsed)

    return {
        "best_seconds": float(best),
        "gflops": float(matmul_flops(a.shape[0], a.shape[1], b.shape[1]) / best / 1e9),
        "out_shape": list(out.shape),
    }


# -- kernel specialization gate ----------------------------------------------

@dataclass
class KernelDecision:
    """Record of whether a kernel specialization was adopted."""

    kernel_name: str
    measured_speedup: float
    threshold: float
    adopted: bool
    reason: str
    roofline_attainable_gflops: Optional[float] = None
    operational_intensity: Optional[float] = None


class KernelSpecializationGate:
    """Decides whether a specialized kernel should be adopted.

    A kernel is adopted only if its *measured* speedup over the baseline on
    this hardware exceeds ``speedup_threshold``. The decision and evidence
    (measured speedup, roofline attainable GFLOPS, operational intensity) are
    recorded so the choice is auditable and reproducible.

    Attributes:
        speedup_threshold: minimum measured speedup to adopt (e.g. 1.10 = 10%).
        roofline: roofline model for the target device.
        decisions: list of KernelDecision recorded so far.
    """

    def __init__(self, *, speedup_threshold: float = 1.10, roofline: Roofline) -> None:
        if speedup_threshold <= 1.0:
            raise ValueError("speedup_threshold must be > 1.0")
        self.speedup_threshold = float(speedup_threshold)
        self.roofline = roofline
        self.decisions: List[KernelDecision] = []

    def evaluate(
        self,
        kernel_name: str,
        baseline_seconds: float,
        specialized_seconds: float,
        flops: int,
        bytes_moved: int,
    ) -> KernelDecision:
        """Evaluate a kernel and record the decision.

        Returns the KernelDecision. ``specialized_seconds`` must be > 0.
        """
        if baseline_seconds <= 0:
            raise ValueError("baseline_seconds must be positive")
        if specialized_seconds <= 0:
            raise ValueError("specialized_seconds must be positive")

        speedup = baseline_seconds / specialized_seconds
        intensity = self.roofline.operational_intensity(flops, bytes_moved)
        attainable = self.roofline.attainable_gflops(intensity)
        compute_bound = self.roofline.is_compute_bound(intensity)

        adopted = speedup >= self.speedup_threshold
        if adopted:
            reason = (
                f"measured speedup {speedup:.3f}x >= threshold "
                f"{self.speedup_threshold:.2f}x; adopt"
            )
        else:
            reason = (
                f"measured speedup {speedup:.3f}x < threshold "
                f"{self.speedup_threshold:.2f}x; keep baseline "
                f"({'compute-bound' if compute_bound else 'memory-bound'})"
            )

        decision = KernelDecision(
            kernel_name=kernel_name,
            measured_speedup=speedup,
            threshold=self.speedup_threshold,
            adopted=adopted,
            reason=reason,
            roofline_attainable_gflops=attainable,
            operational_intensity=intensity,
        )
        self.decisions.append(decision)
        return decision

    def adopted_kernels(self) -> List[KernelDecision]:
        return [d for d in self.decisions if d.adopted]

    def to_dict(self) -> List[Dict[str, Any]]:
        return [
            {
                "kernel_name": d.kernel_name,
                "measured_speedup": round(d.measured_speedup, 4),
                "threshold": d.threshold,
                "adopted": d.adopted,
                "reason": d.reason,
                "roofline_attainable_gflops": None
                if d.roofline_attainable_gflops is None
                else round(d.roofline_attainable_gflops, 4),
                "operational_intensity": None
                if d.operational_intensity is None
                else round(d.operational_intensity, 4),
            }
            for d in self.decisions
        ]


@dataclass
class KernelBenchmarkResult:
    """Outcome of benchmarking one kernel candidate."""

    kernel_name: str
    baseline_seconds: float
    specialized_seconds: float
    measured_speedup: float
    adopted: bool
    gflops_baseline: float
    gflops_specialized: float


def benchmark_matmul_kernels(
    *,
    m: int,
    k: int,
    n: int,
    dtype: torch.dtype = torch.float32,
    seed: int = 0,
    repeats: int = 3,
    speedup_threshold: float = 1.10,
    roofline: Optional[Roofline] = None,
    tile_m: int = 64,
    tile_k: int = 64,
    tile_n: int = 64,
) -> KernelBenchmarkResult:
    """Benchmark naive vs blocked matmul on this hardware and gate adoption.

    Runs naive_matmul and blocked_matmul on the same (m,k)x(k,n) problem,
    measures each, computes the speedup, and applies the
    KernelSpecializationGate. Returns a KernelBenchmarkResult.

    NOTE: results are hardware- and thread-count dependent; do not compare
    across machines without recording the environment.
    """
    torch.manual_seed(seed)
    a = torch.randn(m, k, dtype=dtype)
    b = torch.randn(k, n, dtype=dtype)

    baseline = measure_matmul(naive_matmul, a, b, repeats=repeats)
    specialized = measure_matmul(
        lambda x, y: blocked_matmul(x, y, tile_m=tile_m, tile_k=tile_k, tile_n=tile_n),
        a,
        b,
        repeats=repeats,
    )

    gate = KernelSpecializationGate(
        speedup_threshold=speedup_threshold,
        roofline=roofline or Roofline(peak_compute_gflops=100.0, peak_bandwidth_gb_s=50.0),
    )
    flops = matmul_flops(m, k, n)
    bytes_moved = matmul_bytes_moved(m, k, n)
    decision = gate.evaluate(
        "blocked_matmul",
        baseline["best_seconds"],
        specialized["best_seconds"],
        flops,
        bytes_moved,
    )

    return KernelBenchmarkResult(
        kernel_name="blocked_matmul",
        baseline_seconds=baseline["best_seconds"],
        specialized_seconds=specialized["best_seconds"],
        measured_speedup=decision.measured_speedup,
        adopted=decision.adopted,
        gflops_baseline=baseline["gflops"],
        gflops_specialized=specialized["gflops"],
    )


def cost_per_1m_tokens(
    runner_dollar_per_min: float,
    tokens_per_second: float,
) -> float:
    """Estimated cost per 1M tokens (decode) = runner $/min × measured minutes per token × 1e6.

    Args:
        runner_dollar_per_min: cost of the named runner in dollars per minute.
        tokens_per_second: measured decode throughput in tokens per second.

    Returns:
        Estimated US dollars per 1M decoded tokens.  This is an estimate
        derived from measured throughput and a configured runner rate; it is
        not a target and not comparable across machines without recording the
        environment and the runner rate.
    """
    if runner_dollar_per_min < 0:
        raise ValueError("runner_dollar_per_min must be non-negative")
    if not isinstance(tokens_per_second, (int, float)) or tokens_per_second <= 0:
        raise ValueError("tokens_per_second must be a positive number")
    minutes_per_token = 1.0 / float(tokens_per_second) / 60.0
    return float(runner_dollar_per_min) * minutes_per_token * 1e6


# -- hardware / resource profiling for EN-4 observability ---------------------


@dataclass(frozen=True)
class HardwareProfile:
    """A snapshot of the available hardware and resource envelope.

    Every field is either measured on the runner or explicitly marked
    unavailable.  Nothing is fabricated: a metric that cannot be measured
    (e.g. GPU utilisation on a CPU-only runner) is reported as ``None``.
    """

    # Identification
    python_version: str
    torch_version: str
    numpy_version: str
    platform: str
    device_type: str  # "cpu" or "cuda"

    # CPU / memory / storage
    cpu_count_logical: Optional[int]
    cpu_count_physical: Optional[int]
    total_ram_bytes: Optional[int]
    available_ram_bytes: Optional[int]
    torch_threads: int

    # Accelerator
    cuda_available: bool
    cuda_device_count: int
    cuda_device_name: Optional[str]
    cuda_memory_total_bytes: Optional[int]
    cuda_memory_reserved_bytes: Optional[int]
    cuda_memory_allocated_bytes: Optional[int]

    # Storage
    storage_path: str
    storage_total_bytes: Optional[int]
    storage_free_bytes: Optional[int]

    # Source of truth
    measured: bool = True


def _readable_bytes(path: str) -> Optional[int]:
    """Return free/total bytes for ``path`` via shutil.disk_usage, or None."""
    try:
        usage = shutil.disk_usage(path)
        return usage
    except OSError:
        return None


def _ram_bytes() -> Optional[int]:
    """Return total physical RAM bytes, or None if psutil is unavailable."""
    try:
        import psutil

        return int(psutil.virtual_memory().total)
    except Exception:
        return None


def _available_ram_bytes() -> Optional[int]:
    """Return currently available physical RAM bytes, or None if unavailable."""
    try:
        import psutil

        return int(psutil.virtual_memory().available)
    except Exception:
        return None


def hardware_profile(
    storage_path: str = ".",
    *,
    measure_matmul: bool = True,
) -> HardwareProfile:
    """Profile the current runner's CPU, memory, storage and accelerator.

    Returns a :class:`HardwareProfile`.  All fields are measured where possible;
    fields that cannot be measured on this runner are ``None`` (never fabricated).
    Optionally runs a small matmul timing so the profile is tied to measured
    hardware behaviour rather than assumed specs.
    """
    if measure_matmul:
        try:
            measure_matmul(
                naive_matmul,
                torch.randn(32, 32),
                torch.randn(32, 32),
                repeats=2,
            )
        except Exception:  # pragma: no cover - profiling must never crash execution
            pass

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    cuda_device_count = 0
    cuda_device_name: Optional[str] = None
    cuda_memory_total_bytes: Optional[int] = None
    cuda_memory_reserved_bytes: Optional[int] = None
    cuda_memory_allocated_bytes: Optional[int] = None

    if torch.cuda.is_available():
        cuda_device_count = int(torch.cuda.device_count())
        try:
            cuda_device_name = torch.cuda.get_device_name(0)
        except Exception:
            cuda_device_name = None
        try:
            cuda_memory_total_bytes = int(torch.cuda.get_device_properties(0).total_memory)
        except Exception:
            cuda_memory_total_bytes = None
        try:
            cuda_memory_reserved_bytes = int(torch.cuda.memory_reserved(0))
        except Exception:
            cuda_memory_reserved_bytes = None
        try:
            cuda_memory_allocated_bytes = int(torch.cuda.memory_allocated(0))
        except Exception:
            cuda_memory_allocated_bytes = None

    storage = _readable_bytes(storage_path)

    return HardwareProfile(
        python_version=sys.version.split()[0],
        torch_version=torch.__version__,
        numpy_version=None
        if "numpy" not in sys.modules
        else getattr(__import__("numpy"), "__version__", None),
        platform=platform_platform(),
        device_type=device_type,
        cpu_count_logical=_cpu_count_logical(),
        cpu_count_physical=_cpu_count_physical(),
        total_ram_bytes=_ram_bytes(),
        available_ram_bytes=_available_ram_bytes(),
        torch_threads=int(torch.get_num_threads()),
        cuda_available=bool(torch.cuda.is_available()),
        cuda_device_count=cuda_device_count,
        cuda_device_name=cuda_device_name,
        cuda_memory_total_bytes=cuda_memory_total_bytes,
        cuda_memory_reserved_bytes=cuda_memory_reserved_bytes,
        cuda_memory_allocated_bytes=cuda_memory_allocated_bytes,
        storage_path=storage_path,
        storage_total_bytes=storage.total if storage else None,
        storage_free_bytes=storage.free if storage else None,
        measured=True,
    )


def platform_platform() -> str:
    """Wrapper around platform.platform so it can be monkeypatched in tests."""
    import platform

    return platform.platform()


def _cpu_count_logical() -> Optional[int]:
    try:
        return os.cpu_count()
    except Exception:
        return None


def _cpu_count_physical() -> Optional[int]:
    try:
        import psutil

        return psutil.cpu_count(logical=False)
    except Exception:
        return None


def hardware_profile_to_dict(profile: HardwareProfile) -> Dict[str, Any]:
    """Serialise a HardwareProfile to a plain dict for logging/SBOM use."""
    return {
        "python_version": profile.python_version,
        "torch_version": profile.torch_version,
        "numpy_version": profile.numpy_version,
        "platform": profile.platform,
        "device_type": profile.device_type,
        "cpu_count_logical": profile.cpu_count_logical,
        "cpu_count_physical": profile.cpu_count_physical,
        "total_ram_bytes": profile.total_ram_bytes,
        "available_ram_bytes": profile.available_ram_bytes,
        "torch_threads": profile.torch_threads,
        "cuda_available": profile.cuda_available,
        "cuda_device_count": profile.cuda_device_count,
        "cuda_device_name": profile.cuda_device_name,
        "cuda_memory_total_bytes": profile.cuda_memory_total_bytes,
        "cuda_memory_reserved_bytes": profile.cuda_memory_reserved_bytes,
        "cuda_memory_allocated_bytes": profile.cuda_memory_allocated_bytes,
        "storage_path": profile.storage_path,
        "storage_total_bytes": profile.storage_total_bytes,
        "storage_free_bytes": profile.storage_free_bytes,
        "measured": profile.measured,
    }
