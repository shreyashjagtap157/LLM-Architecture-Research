"""Safety canary detectors for the laboratory.

Deterministic, synthetic prompt-injection and data-poisoning canary detectors
for measuring per-class pass rates. Regression canaries only — not a production
safety defense. See lab/safety/canaries.py.
"""

from __future__ import annotations

from lab.safety.canaries import (
    INJECTION_PATTERNS,
    InjectionCanary,
    InjectionDetector,
    PoisoningCanary,
    PoisoningDetector,
)

__all__ = [
    "INJECTION_PATTERNS",
    "InjectionCanary",
    "InjectionDetector",
    "PoisoningCanary",
    "PoisoningDetector",
]
