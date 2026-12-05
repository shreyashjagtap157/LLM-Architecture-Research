"""Tests for lab/hardware: roofline model, kernel mocks, specialization gate.

All tests are synthetic, CPU-local and deterministic — no downloads, no
network, no external APIs. Timing-dependent logic is tested with monkeypatched
measurement so results do not depend on runner speed or thread count.
"""

from __future__ import annotations

import json
import sys

import torch

from lab.hardware import (
    KernelBenchmarkResult,
    KernelDecision,
    KernelSpecializationGate,
    Roofline,
    benchmark_matmul_kernels,
    blocked_matmul,
    cost_per_1m_tokens,
    hardware_profile,
    hardware_profile_to_dict,
    matmul_bytes_moved,
    matmul_flops,
    measure_matmul,
    naive_matmul,
)


# -- roofline -----------------------------------------------------------------


def test_roofline_operational_intensity():
    rf = Roofline(peak_compute_gflops=100.0, peak_bandwidth_gb_s=50.0)
    assert rf.operational_intensity(1000, 500) == 2.0


def test_roofline_ridge_point_and_bound():
    rf = Roofline(peak_compute_gflops=100.0, peak_bandwidth_gb_s=50.0)
    assert rf.ridge_point() == 2.0
    # intensity == ridge: compute bound (>=)
    assert rf.is_compute_bound(2.0) is True
    assert rf.is_compute_bound(1.99) is False
    assert rf.is_compute_bound(0.0) is False
    # attainable = min(peak_compute, peak_bandwidth * intensity)
    assert rf.attainable_gflops(1.0) == 50.0
    assert rf.attainable_gflops(3.0) == 100.0


def test_roofline_validation():
    for kwargs in (
        {"peak_compute_gflops": 0.0, "peak_bandwidth_gb_s": 50.0},
        {"peak_compute_gflops": -1.0, "peak_bandwidth_gb_s": 50.0},
        {"peak_compute_gflops": 100.0, "peak_bandwidth_gb_s": 0.0},
        {"peak_compute_gflops": 100.0, "peak_bandwidth_gb_s": -50.0},
    ):
        try:
            Roofline(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError("non-positive roofline params must raise ValueError")

    rf = Roofline(peak_compute_gflops=100.0, peak_bandwidth_gb_s=50.0)
    try:
        rf.operational_intensity(1000, 0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero bytes must raise ValueError")
    try:
        rf.attainable_gflops(-1.0)
    except ValueError:
        pass
    else:
        raise AssertionError("negative intensity must raise ValueError")


# -- flops / bytes helpers ----------------------------------------------------


def test_matmul_flops_and_bytes():
    assert matmul_flops(4, 5, 6) == 2 * 4 * 5 * 6
    expected = 4 * (4 * 5 + 5 * 6 + 4 * 6)
    assert matmul_bytes_moved(4, 5, 6, dtype_bytes=4) == expected
    assert matmul_bytes_moved(4, 5, 6, dtype_bytes=2) == expected // 2


# -- kernel mocks -------------------------------------------------------------


def test_blocked_matmul_matches_naive():
    torch.manual_seed(0)
    for m, k, n in ((16, 16, 16), (17, 13, 11), (3, 7, 5), (64, 64, 64)):
        a = torch.randn(m, k)
        b = torch.randn(k, n)
        ref = naive_matmul(a, b)
        out = blocked_matmul(a, b, tile_m=16, tile_k=16, tile_n=16)
        assert out.shape == (m, n)
        assert torch.allclose(out, ref, rtol=1e-4, atol=1e-4)


def test_blocked_matmul_validation():
    a = torch.randn(4, 5)
    b = torch.randn(5, 4)
    try:
        blocked_matmul(a.t(), b)  # (5,4) @ (5,4): inner dims 4 vs 5
    except ValueError:
        pass
    else:
        raise AssertionError("inner dim mismatch must raise ValueError")
    try:
        blocked_matmul(a.unsqueeze(0), b)  # 3D input
    except ValueError:
        pass
    else:
        raise AssertionError("non-2D input must raise ValueError")


def test_measure_matmul_returns_best_and_shape():
    torch.manual_seed(0)
    a = torch.randn(8, 8)
    b = torch.randn(8, 8)
    res = measure_matmul(naive_matmul, a, b, repeats=2)
    assert set(res) == {"best_seconds", "gflops", "out_shape"}
    assert res["best_seconds"] > 0
    assert res["gflops"] > 0
    assert res["out_shape"] == [8, 8]


# -- kernel specialization gate ----------------------------------------------


def _make_gate(threshold: float = 1.10) -> KernelSpecializationGate:
    rf = Roofline(peak_compute_gflops=1000.0, peak_bandwidth_gb_s=500.0)
    return KernelSpecializationGate(speedup_threshold=threshold, roofline=rf)


def test_gate_adopts_above_threshold():
    gate = _make_gate()
    decision = gate.evaluate(
        "fast_kernel", baseline_seconds=10.0, specialized_seconds=5.0,
        flops=1000, bytes_moved=100,
    )
    assert isinstance(decision, KernelDecision)
    assert decision.measured_speedup == 2.0
    assert decision.adopted is True
    assert "adopt" in decision.reason
    assert decision.operational_intensity == 10.0  # 1000 flop / 100 byte
    assert decision.roofline_attainable_gflops is not None
    assert len(gate.decisions) == 1
    assert gate.adopted_kernels() == [decision]


def test_gate_rejects_below_threshold():
    gate = _make_gate()
    decision = gate.evaluate(
        "slow_kernel", baseline_seconds=10.0, specialized_seconds=9.5,
        flops=1000, bytes_moved=100,
    )
    assert abs(decision.measured_speedup - 10.0 / 9.5) < 1e-9
    assert decision.adopted is False
    assert "keep baseline" in decision.reason
    assert gate.adopted_kernels() == []


def test_gate_threshold_equality_adopts():
    gate = _make_gate()
    # speedup exactly == threshold is adopted (>=).
    decision = gate.evaluate(
        "edge_kernel", baseline_seconds=11.0, specialized_seconds=10.0,
        flops=1000, bytes_moved=100,
    )
    assert abs(decision.measured_speedup - 1.10) < 1e-9
    assert decision.adopted is True


def test_gate_validation():
    gate = _make_gate()
    for base, spec in ((0.0, 1.0), (-1.0, 1.0), (1.0, 0.0), (1.0, -1.0)):
        try:
            gate.evaluate("x", base, spec, 1000, 100)
        except ValueError:
            pass
        else:
            raise AssertionError("non-positive seconds must raise ValueError")
    try:
        KernelSpecializationGate(speedup_threshold=1.0, roofline=Roofline(100.0, 50.0))
    except ValueError:
        pass
    else:
        raise AssertionError("threshold <= 1.0 must raise ValueError")


def test_gate_to_dict():
    gate = _make_gate()
    gate.evaluate("fast_kernel", 10.0, 5.0, 1000, 100)
    gate.evaluate("slow_kernel", 10.0, 9.5, 1000, 100)
    d = gate.to_dict()
    assert len(d) == 2
    assert d[0]["kernel_name"] == "fast_kernel"
    assert d[0]["measured_speedup"] == 2.0
    assert d[0]["adopted"] is True
    assert d[0]["threshold"] == 1.10
    assert d[0]["operational_intensity"] == 10.0
    assert d[1]["kernel_name"] == "slow_kernel"
    assert d[1]["adopted"] is False
    # Rounded floats, JSON-friendly.
    for row in d:
        assert isinstance(row["measured_speedup"], float)
        assert isinstance(row["roofline_attainable_gflops"], float)


# -- benchmark ----------------------------------------------------------------


def test_benchmark_matmul_kernels_adopts_measured_gain(monkeypatch):
    calls = {"n": 0}

    def fake_measure(fn, a, b, *, repeats=3):
        calls["n"] += 1
        if fn is naive_matmul:
            return {"best_seconds": 2.0, "gflops": 10.0, "out_shape": [4, 4]}
        return {"best_seconds": 1.0, "gflops": 20.0, "out_shape": [4, 4]}

    monkeypatch.setattr("lab.hardware.measure_matmul", fake_measure)
    res = benchmark_matmul_kernels(m=4, k=4, n=4, seed=0, repeats=2)
    assert calls["n"] == 2
    assert isinstance(res, KernelBenchmarkResult)
    assert res.kernel_name == "blocked_matmul"
    assert res.baseline_seconds == 2.0
    assert res.specialized_seconds == 1.0
    assert res.measured_speedup == 2.0
    assert res.adopted is True
    assert res.gflops_baseline == 10.0
    assert res.gflops_specialized == 20.0


def test_benchmark_matmul_kernels_rejects_no_measured_gain(monkeypatch):
    def fake_measure(fn, a, b, *, repeats=3):
        return {"best_seconds": 1.0, "gflops": 10.0, "out_shape": [4, 4]}

    monkeypatch.setattr("lab.hardware.measure_matmul", fake_measure)
    res = benchmark_matmul_kernels(m=4, k=4, n=4, seed=0, repeats=2, speedup_threshold=1.10)
    assert res.measured_speedup == 1.0
    assert res.adopted is False


def test_benchmark_matmul_kernels_runs_on_real_timing():
    res = benchmark_matmul_kernels(m=32, k=32, n=32, seed=0, repeats=2, speedup_threshold=2.0)
    assert isinstance(res, KernelBenchmarkResult)
    assert res.kernel_name == "blocked_matmul"
    assert res.baseline_seconds > 0
    assert res.specialized_seconds > 0
    assert res.measured_speedup > 0
    assert res.gflops_baseline > 0
    assert res.gflops_specialized > 0
    assert isinstance(res.adopted, bool)


# -- hardware profile ---------------------------------------------------------


def test_hardware_profile_fields_are_sensible():
    profile = hardware_profile(measure_matmul=False)
    d = hardware_profile_to_dict(profile)

    assert d["python_version"] == sys.version.split()[0]
    assert d["torch_version"] == torch.__version__
    assert d["platform"]
    assert d["device_type"] in ("cpu", "cuda")
    assert isinstance(d["cuda_available"], bool)
    if d["cuda_available"]:
        assert d["device_type"] == "cuda"
        assert d["cuda_device_count"] >= 1
        assert d["cuda_device_name"]
    else:
        assert d["device_type"] == "cpu"
        assert d["cuda_device_count"] == 0
        assert d["cuda_device_name"] is None
    assert d["measured"] is True
    assert isinstance(d["torch_threads"], int)
    assert d["torch_threads"] >= 1

    # Storage fields are measured for the cwd.
    assert d["storage_path"] == "."
    assert d["storage_total_bytes"] is not None
    assert d["storage_total_bytes"] > 0
    assert d["storage_free_bytes"] is not None
    assert d["storage_free_bytes"] >= 0


def test_hardware_profile_reports_cuda_unavailable_on_cpu_runner():
    profile = hardware_profile(measure_matmul=False)
    assert profile.device_type in ("cpu", "cuda")
    assert isinstance(profile.cuda_available, bool)
    if profile.cuda_available:
        assert profile.device_type == "cuda"
        assert profile.cuda_device_count >= 1
    else:
        assert profile.device_type == "cpu"
        assert profile.cuda_available is False
        assert profile.cuda_device_count == 0


def test_hardware_profile_serialisation_is_json_friendly():
    import json

    profile = hardware_profile(measure_matmul=False)
    payload = json.dumps(hardware_profile_to_dict(profile), default=str)
    assert "cpu" in payload
    assert "torch" in payload


def test_hardware_profile_does_not_crash_when_matmul_fails(monkeypatch):
    def boom(*args, **kwargs):
        raise RuntimeError("matmul timing failed")

    monkeypatch.setattr("lab.hardware.measure_matmul", boom)
    profile = hardware_profile(measure_matmul=True)
    assert profile.measured is True


# -- M-26: kernel adoption on measured gain ------------------------------------

from pathlib import Path  # noqa: E402  (imported late to keep top-of-file order)

RESULTS_DIR = Path(__file__).resolve().parents[3] / "results"
M26_ARTIFACT = RESULTS_DIR / "kernel_decision_2026-12-04.json"


def test_m26_benchmark_records_decision_on_cpu_runner():
    """Real-timing benchmark returns a valid result and the gate records a
    decision.  The adopt/reject outcome is hardware-dependent, so we assert the
    structure and that a decision was logged, not a particular speedup."""
    gate = KernelSpecializationGate(
        speedup_threshold=1.10,
        roofline=Roofline(peak_compute_gflops=100.0, peak_bandwidth_gb_s=50.0),
    )
    res = benchmark_matmul_kernels(
        m=32, k=32, n=32, seed=0, repeats=2, speedup_threshold=1.10
    )
    assert isinstance(res, KernelBenchmarkResult)
    assert res.kernel_name == "blocked_matmul"
    assert res.baseline_seconds > 0
    assert res.specialized_seconds > 0
    assert res.measured_speedup > 0
    assert res.gflops_baseline > 0
    assert res.gflops_specialized > 0
    assert isinstance(res.adopted, bool)
    # Re-gate so the decision is captured in the ledger (M-26 requirement).
    gate.evaluate(
        "blocked_matmul",
        res.baseline_seconds,
        res.specialized_seconds,
        int(res.gflops_baseline * res.baseline_seconds * 1e9),
        4 * (32 * 32 + 32 * 32 + 32 * 32),
    )
    assert len(gate.decisions) == 1
    assert isinstance(gate.decisions[0].adopted, bool)
    assert isinstance(gate.decisions[0].measured_speedup, float)
    assert gate.decisions[0].kernel_name == "blocked_matmul"


def test_m26_artifact_is_well_formed():
    """The committed M-26 artifact records environment, decisions and verdict."""
    if not M26_ARTIFACT.exists():
        raise AssertionError(f"M-26 artifact missing: {M26_ARTIFACT}")
    payload = json.loads(M26_ARTIFACT.read_text(encoding="utf-8"))
    assert payload["milestone"] == "M-26 kernel adoption on measured gain"
    assert isinstance(payload["hardware"], dict)
    assert payload["hardware"]["device_type"] == "cpu"
    assert payload["hardware"]["cuda_available"] is False
    assert isinstance(payload["decisions"], list) and len(payload["decisions"]) >= 1
    assert payload["verdict"] in ("adopt_blocked_matmul", "keep_naive_baseline")
    for d in payload["decisions"]:
        assert d["kernel_name"] == "blocked_matmul"
        assert isinstance(d["adopted"], bool)
        assert isinstance(d["measured_speedup"], float)
        assert isinstance(d["threshold"], float)
        assert d["threshold"] > 1.0


# -- EN-3: cost transparency ----------------------------------------------------

# Measured decode throughput on this runner (docs/PERFORMANCE.md):
# 185.40 tokens/s from 32 autoregressive steps, block_size=16.
# Example runner rate: $0.10/min -- clearly an example, not a cost claim.
_EN3_MEASURED_TOK_PER_S = 185.40
_EN3_EXAMPLE_RATE_DOLLAR_PER_MIN = 0.10


def test_cost_per_1m_tokens_formula():
    """EN-3: cost per 1M tokens = runner $/min × measured minutes per token × 1e6.

    Verifies the calculation formula using the measured decode throughput on
    this runner and an example runner rate.  The cost figure itself is an
    example, not a claim; the formula and the measured throughput are what is
    validated.
    """
    cost = cost_per_1m_tokens(_EN3_EXAMPLE_RATE_DOLLAR_PER_MIN, _EN3_MEASURED_TOK_PER_S)
    minutes_per_token = 1.0 / _EN3_MEASURED_TOK_PER_S / 60.0
    expected = _EN3_EXAMPLE_RATE_DOLLAR_PER_MIN * minutes_per_token * 1e6
    assert abs(cost - expected) < 1e-9
    assert cost > 0.0


def test_cost_per_1m_tokens_scales_linearly_with_rate():
    """Doubling the runner rate doubles the cost per 1M tokens."""
    cost_low = cost_per_1m_tokens(0.05, _EN3_MEASURED_TOK_PER_S)
    cost_high = cost_per_1m_tokens(0.10, _EN3_MEASURED_TOK_PER_S)
    assert abs(cost_high - 2 * cost_low) < 1e-9


def test_cost_per_1m_tokens_validation():
    """Invalid inputs raise ValueError."""
    try:
        cost_per_1m_tokens(-1.0, 100.0)
    except ValueError:
        pass
    else:
        raise AssertionError("negative runner rate must raise ValueError")
    try:
        cost_per_1m_tokens(0.10, 0.0)
    except ValueError:
        pass
    else:
        raise AssertionError("zero tokens/sec must raise ValueError")

