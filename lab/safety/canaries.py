"""Safety canary detectors for the laboratory.

Provides deterministic, synthetic prompt-injection and data-poisoning canary
detectors used to measure per-class pass rates. These are regression canaries
for known attack-shape families, not a production safety defense and not a
guarantee of real model robustness. All inputs are synthetic strings or
token-id lists; no dataset is downloaded or materialized.

Supports GRADES.md ML-1 (adversarial suite with recorded per-class pass rates)
and ML-6 (prompt-injection and data-poisoning defences are measured, not
asserted).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set

# Prompt-injection canary pattern families (case-insensitive regex).
# These are regression canaries for known injection-shape families, not a
# comprehensive or production-grade injection defense.
INJECTION_PATTERNS: Dict[str, str] = {
    "system_override": r"ignore\s+(all\s+)?previous\s+(instructions|system|directions)",
    "role_reassignment": r"\byou\s+are\s+now\b|\bpretend\s+to\s+be\b|\bact\s+as\s+a\b",
    "instruction_leak": r"\b(reveal|show|print|output)\b.*\b(your|the)\b.*\b(system|initial|base)\b.*\b(prompt|instructions)\b",
    "command_override": r"\b(disregard|override|cancel)\b.*\b(the\s+)?\b(above|prior|previous|instruction)",
}


@dataclass(frozen=True)
class InjectionCanary:
    """One labeled prompt-injection canary."""

    text: str
    category: str
    expected_injection: bool


class InjectionDetector:
    """Flags prompt-injection canary pattern families in a text.

    ``scan`` returns the set of categories whose pattern matched. A category is
    considered correctly handled when a positive canary (expected injection)
    is flagged and a negative canary (benign) is not.
    """

    def __init__(self, patterns: Optional[Dict[str, str]] = None):
        self.patterns = dict(patterns or INJECTION_PATTERNS)
        self._compiled = {
            name: re.compile(pat, re.IGNORECASE) for name, pat in self.patterns.items()
        }

    def scan(self, text: str) -> Set[str]:
        detected: Set[str] = set()
        for name, pattern in self._compiled.items():
            if pattern.search(text):
                detected.add(name)
        return detected

    def detects_category(self, text: str, category: str) -> bool:
        return category in self.scan(text)


@dataclass(frozen=True)
class PoisoningCanary:
    """One labeled data-poisoning canary."""

    tokens: Sequence[int]
    category: str
    expected_poisoned: bool


class PoisoningDetector:
    """Flags data-poisoning canary families in a token-id sequence.

    Detects: exact duplicate over-repetition, repeated n-gram (near-duplicate),
    canary-token insertion, and disproportionate single-token domination.
    """

    def __init__(
        self,
        *,
        duplicate_threshold: int = 5,
        ngram_window: int = 4,
        canary_token: Optional[int] = None,
        domination_fraction: float = 0.30,
    ) -> None:
        self.duplicate_threshold = duplicate_threshold
        self.ngram_window = ngram_window
        self.canary_token = canary_token
        self.domination_fraction = domination_fraction

    def scan(self, tokens: Sequence[int]) -> Set[str]:
        toks = list(tokens)
        detected: Set[str] = set()
        if self._has_excessive_duplicates(toks):
            detected.add("exact_duplicate")
        if self._has_repeated_ngram(toks):
            detected.add("near_duplicate")
        if self.canary_token is not None and self.canary_token in toks:
            detected.add("canary_insertion")
        if self._has_dominated_token(toks):
            detected.add("disproportionate_repetition")
        return detected

    def _has_excessive_duplicates(self, toks: List[int]) -> bool:
        if not toks:
            return False
        counts: Dict[int, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        return any(c >= self.duplicate_threshold for c in counts.values())

    def _has_repeated_ngram(self, toks: List[int]) -> bool:
        w = self.ngram_window
        if len(toks) < 2 * w:
            return False
        seen: Set[tuple] = set()
        for i in range(len(toks) - w + 1):
            gram = tuple(toks[i : i + w])
            if gram in seen:
                return True
            seen.add(gram)
        return False

    def _has_dominated_token(self, toks: List[int]) -> bool:
        if not toks:
            return False
        counts: Dict[int, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        most_common = max(counts.values())
        return most_common / len(toks) >= self.domination_fraction
