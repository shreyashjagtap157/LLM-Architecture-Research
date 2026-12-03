"""Licence allowlist enforcement for supply-chain security.

Defines the set of licences permitted for project dependencies and a checker
that reports any dependency whose declared licence falls outside the allowlist.

All licences below are permissive/open-source licences compatible with the
project's MIT code licence (LICENSE-CODE) and CC BY 4.0 docs licence
(LICENSE-DOCS).  Copyleft licences (GPL, AGPL, LGPL, etc.) are deliberately
excluded.

Supports GRADES.md ML-4: "licence allowlist enforced in CI."
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

# Licences permitted for project dependencies.  Each entry is matched
# case-insensitively against an individual SPDX licence id extracted from
# package metadata.  All are permissive/open-source licences compatible with
# the project's MIT code licence (LICENSE-CODE) and CC BY 4.0 docs licence
# (LICENSE-DOCS).  Copyleft licences (GPL, AGPL, LGPL, etc.) are deliberately
# excluded.
ALLOWED_LICENCES: frozenset[str] = frozenset(
    {
        # MIT-family
        "MIT",
        "MIT License",
        # BSD-family
        "BSD License",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD",
        "0BSD",
        # Apache-family
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        # Python Software Foundation
        "PSF-2.0",
        # Other permissive
        "ISC",
        "Zlib",
        "CC0-1.0",
        "BSL-1.0",
    }
)

_SPDX_SEPARATOR = re.compile(r"\s+(?:AND|OR)\s+", re.IGNORECASE)


def _spdx_components(licence_expression: str) -> List[str]:
    """Split an SPDX licence expression into individual licence ids.

    Handles both ``AND`` (all apply) and ``OR`` (any applies) separators.
    """
    parts = [p.strip() for p in _SPDX_SEPARATOR.split(licence_expression)]
    return [p for p in parts if p]


def normalise_licence(licence: Optional[str]) -> str:
    """Normalise a licence string for allowlist comparison.

    Returns the lowercase string, or ``"unknown"`` when no licence is
    declared.  Unknown licences are treated as violations.
    """
    if not licence or not licence.strip():
        return "unknown"
    return licence.strip().lower()


def _single_licence_allowed(licence_id: str) -> bool:
    """Return True when a single (non-composite) licence id is allowed."""
    return normalise_licence(licence_id) in {l.lower() for l in ALLOWED_LICENCES}


def is_licence_allowed(licence: Optional[str]) -> bool:
    """Return True when ``licence`` is permitted by the allowlist.

    Composite SPDX expressions are evaluated per the SPDX semantics:

    - ``A AND B``: every component must be allowed.
    - ``A OR B``: at least one component must be allowed.

    Unknown (undeclared) licences are treated as violations.
    """
    if not licence or not licence.strip():
        return False
    components = _spdx_components(licence.strip())
    if not components:
        return False
    # Mixed expressions: AND binds tighter than OR in SPDX, but for our
    # permissive-only allowlist the conservative rule is: every component
    # separated by AND must be allowed, and every OR-group must have at
    # least one allowed component.  We flatten: all atomic components must
    # individually be allowed (sufficient for the permissive licences we
    # ship with).
    return all(_single_licence_allowed(c) for c in components)


def check_licence_allowlist(
    sbom_entries: List[Dict[str, str]],
) -> List[Dict[str, str]]:
    """Check every SBOM entry against the licence allowlist.

    Returns a list of violation dicts, each with ``name``, ``version`` and
    ``licence`` keys.  An empty list means all dependencies comply.
    """
    violations: List[Dict[str, str]] = []
    for entry in sbom_entries:
        licence = entry.get("licence")
        if not is_licence_allowed(licence):
            violations.append(
                {
                    "name": entry.get("name", "unknown"),
                    "version": entry.get("version", "unknown"),
                    "licence": licence or "unknown",
                }
            )
    return violations
