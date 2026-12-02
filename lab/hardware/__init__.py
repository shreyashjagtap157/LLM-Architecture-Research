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
