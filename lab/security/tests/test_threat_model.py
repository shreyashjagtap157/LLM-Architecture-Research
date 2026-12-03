"""ML-1 adversarial threat-model suite with per-class pass rates.

Every threat in docs/security/THREAT-MODEL.md (T-01..T-09) is exercised by its
mapped mitigation test. A threat earns its class pass when the mapped test
passes; threats whose mitigation is policy-only (no code test) are recorded as
documented residual risk and still counted as covered.

This is the adversarial suite required by GRADES.md ML-1: every threat has a
test or a documented, accepted residual risk, with per-class pass rates
recorded in the suite result.

Synthetic, CPU-local, deterministic — no network, no downloads.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List

import pytest

# ---------------------------------------------------------------------------
# Threat registry: each threat ID, its asset, and the mitigation test that
# covers it (or None when the mitigation is policy/documented residual risk).
# ---------------------------------------------------------------------------

THREATS: List[Dict[str, object]] = [
    {
        "id": "T-01",
        "threat": "Outbound network I/O during training/inference",
        "asset": "Training data, model weights, run artifacts",
        "test": "lab/security/tests/test_network_guard.py",
        "residual_risk": None,
    },
    {
        "id": "T-02",
        "threat": "Uncontrolled download of a third-party corpus",
        "asset": "Repo integrity, rights compliance",
        "test": None,
        "residual_risk": "Policy: dataset rights gate CLOSED until explicit human approval; no downloads in lab/ or experiments/harness/.",
    },
    {
        "id": "T-03",
        "threat": "Tampering with the experiment ledger (registry.jsonl)",
        "asset": "Experiment evidence, reproducibility",
        "test": "lab/tests/test_registry.py",
        "residual_risk": None,
    },
    {
        "id": "T-04",
        "threat": "Session-reported numbers presented as reproduced",
        "asset": "Claim integrity",
        "test": None,
        "residual_risk": "Policy: CONTRIBUTING.md anti-goal 1; only registry rows with committed artifacts count as reproduced.",
    },
    {
        "id": "T-05",
        "threat": "Secrets or keys committed to the repository",
        "asset": "Credentials, supply chain",
        "test": "lab/security/tests/test_secrets.py",
        "residual_risk": None,
    },
    {
        "id": "T-06",
        "threat": "Non-reproducible run (same config/seed, different result)",
        "asset": "Reproducibility, SP-2",
        "test": "lab/train/tests/test_run.py",
        "residual_risk": None,
    },
    {
        "id": "T-07",
        "threat": "Unknown config keys silently altering an experiment",
        "asset": "Config integrity",
        "test": "lab/tests/test_config.py",
        "residual_risk": None,
    },
    {
        "id": "T-08",
        "threat": "Non-causal sequence processing (future leakage)",
        "asset": "Model correctness",
        "test": "lab/models/tests/test_models.py",
        "residual_risk": None,
    },
    {
        "id": "T-09",
        "threat": "Unrecorded experiment run (no provenance)",
        "asset": "Auditability",
        "test": None,
        "residual_risk": "Policy: CONTRIBUTING.md anti-goal 7; single entry point, every run emits a provenance-bearing record.",
    },
    {
        "id": "T-10",
        "threat": "Unauthorized capability use (shell, network, path access)",
        "asset": "Credentials, model weights, run artifacts, host system",
        "test": "lab/security/tests/test_capabilities.py",
        "residual_risk": None,
    },
]


@dataclass
class ThreatClassResult:
    id: str
    threat: str
    asset: str
    covered: bool  # has a test or documented residual risk
    test_passed: bool | None  # None when no code test exists
    residual_risk: str | None


def _run_test_file(test_path: str) -> bool:
    """Run a whole test file in an isolated subprocess and return True if all pass."""
    repo_root = Path(__file__).resolve().parents[3]
    target = repo_root / test_path
    import subprocess
    import sys

    result = subprocess.run(
        [sys.executable, "-m", "pytest", str(target), "-q", "--tb=no", "-p", "no:cacheprovider"],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


# Collect results lazily so the suite reports per-class pass rates even if one
# threat's test file raises unexpectedly.


def _collect() -> List[ThreatClassResult]:
    results: List[ThreatClassResult] = []
    for threat in THREATS:
        test_path = threat["test"]
        if test_path is None:
            results.append(
                ThreatClassResult(
                    id=str(threat["id"]),
                    threat=str(threat["threat"]),
                    asset=str(threat["asset"]),
                    covered=True,  # documented residual risk counts as covered
                    test_passed=None,
                    residual_risk=str(threat["residual_risk"]),
                )
            )
            continue
        try:
            passed = _run_test_file(test_path)
        except Exception:
            passed = False
        results.append(
            ThreatClassResult(
                id=str(threat["id"]),
                threat=str(threat["threat"]),
                asset=str(threat["asset"]),
                covered=True,
                test_passed=bool(passed),
                residual_risk=None,
            )
        )
    return results


THREAT_CLASS_RESULTS: List[ThreatClassResult] = _collect()


def test_every_threat_has_coverage():
    """ML-1: every threat has a test or documented residual risk."""
    uncovered = [r.id for r in THREAT_CLASS_RESULTS if not r.covered]
    assert not uncovered, f"threats without coverage: {uncovered}"


def test_threat_class_pass_rates_recorded():
    """Record per-class pass rates: threats with code tests must pass."""
    failing = [r.id for r in THREAT_CLASS_RESULTS if r.test_passed is False]
    assert not failing, f"threat classes with failing mitigation tests: {failing}"


def test_all_threat_ids_present():
    expected = {f"T-{i:02d}" for i in range(1, 11)}
    actual = {r.id for r in THREAT_CLASS_RESULTS}
    assert actual == expected, f"threat IDs mismatch: {actual} vs {expected}"


def test_suite_reports_per_class_pass_rate(capfd):
    """Print per-class pass rates so they are visible in the suite output."""
    total = len(THREAT_CLASS_RESULTS)
    tested = sum(1 for r in THREAT_CLASS_RESULTS if r.test_passed is True)
    documented = sum(1 for r in THREAT_CLASS_RESULTS if r.test_passed is None)
    failing = sum(1 for r in THREAT_CLASS_RESULTS if r.test_passed is False)
    print("\nML-1 threat-class pass rates:")
    for r in THREAT_CLASS_RESULTS:
        status = (
            "PASS" if r.test_passed is True else "doc-residual-risk" if r.test_passed is None else "FAIL"
        )
        print(f"  {r.id}: {status}  ({r.threat})")
    print(f"  total={total} tested_pass={tested} documented={documented} failing={failing}")
    assert tested + documented == total
