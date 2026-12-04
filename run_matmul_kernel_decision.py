"""M-26 kernel adoption on measured gain.

Benchmarks naive vs blocked matmul on THIS runner and applies the
KernelSpecializationGate to decide whether to adopt the specialized kernel.
Records the hardware environment, per-size speedup and the adopt/reject
decision to a JSON artifact so the choice is auditable and reproducible.

No specialized kernel/runtime path is adopted unless the measured gain on this
hardware exceeds the declared threshold. On a CPU-only runner with small
torch.mm calls, the pure-Python blocked matmul overhead typically dominates, so
the expected honest outcome is "keep baseline" — that is a valid M-26 result.

All inputs synthetic, CPU-local, deterministic. No network, no downloads.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from lab.hardware import (
    HardwareProfile,
    KernelSpecializationGate,
    Roofline,
    benchmark_matmul_kernels,
    hardware_profile,
    hardware_profile_to_dict,
)

# Declared adoption threshold (10% measured speedup). A kernel is adopted only
# if its *measured* speedup on this hardware meets or exceeds this value.
SPEEDUP_THRESHOLD = 1.10

# Problem sizes: small enough to complete on a CPU runner, large enough to be
# representative of a real kernel decision.
SIZES = [(64, 64, 64), (128, 128, 128), (256, 256, 256)]

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
ARTIFACT_PATH = RESULTS_DIR / "kernel_decision_2026-12-04.json"


def _git_sha() -> str:
    import subprocess

    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return os.environ.get("GITHUB_SHA", "")


def main() -> None:
    started = time.time()
    profile = hardware_profile(measure_matmul=False)
    env = hardware_profile_to_dict(profile)

    gate = KernelSpecializationGate(
        speedup_threshold=SPEEDUP_THRESHOLD,
        roofline=Roofline(peak_compute_gflops=100.0, peak_bandwidth_gb_s=50.0),
    )

    decisions = []
    for m, k, n in SIZES:
        res = benchmark_matmul_kernels(
            m=m,
            k=k,
            n=n,
            seed=0,
            repeats=3,
            speedup_threshold=SPEEDUP_THRESHOLD,
        )
        # Re-gate so the decision (with roofline fields) is captured in the gate
        # ledger, mirroring the M-26 "record KernelDecision row" requirement.
        gate.evaluate(
            "blocked_matmul",
            res.baseline_seconds,
            res.specialized_seconds,
            res.gflops_baseline * res.baseline_seconds * 1e9
            if res.baseline_seconds > 0
            else 2 * m * k * n,
            4 * (m * k + k * n + m * n),
        )
        decisions.append(
            {
                "size": [m, k, n],
                "baseline_seconds": res.baseline_seconds,
                "specialized_seconds": res.specialized_seconds,
                "measured_speedup": res.measured_speedup,
                "adopted": res.adopted,
                "gflops_baseline": res.gflops_baseline,
                "gflops_specialized": res.gflops_specialized,
            }
        )

    adopted_kernels = [d.kernel_name for d in gate.adopted_kernels()]
    artifact = {
        "milestone": "M-26 kernel adoption on measured gain",
        "commit": _git_sha(),
        "date_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ"),
        "speedup_threshold": SPEEDUP_THRESHOLD,
        "hardware": env,
        "decisions": gate.to_dict(),
        "adopted_kernels": adopted_kernels,
        "verdict": (
            "adopt_blocked_matmul"
            if adopted_kernels
            else "keep_naive_baseline"
        ),
        "wall_clock_seconds": round(time.time() - started, 3),
        "note": (
            "Results are hardware- and thread-count dependent; do not compare "
            "across machines without recording the environment. The blocked "
            "matmul is a pure-Python reference mock, not an optimized kernel."
        ),
    }

    ARTIFACT_PATH.write_text(
        json.dumps(artifact, indent=2, sort_keys=True), encoding="utf-8"
    )

    print(json.dumps(artifact, indent=2, sort_keys=True))
    print(f"\nArtifact written to {ARTIFACT_PATH}")


if __name__ == "__main__":
    main()
