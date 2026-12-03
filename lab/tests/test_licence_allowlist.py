"""Licence allowlist tests: synthetic, CPU-local, deterministic.

No network, no downloads, no real corpora.  Verifies that the licence
allowlist admits permitted licences and rejects unknown/prohibited ones,
and that the installed SBOM passes the allowlist.
"""

from __future__ import annotations

from lab.licence_allowlist import ALLOWED_LICENCES, check_licence_allowlist, is_licence_allowed
from lab.sbom import generate_sbom


def test_allowlist_admits_permitted_licences():
    for licence in ("MIT", "BSD-3-Clause", "Apache-2.0", "PSF-2.0", "ISC", "Zlib", "0BSD"):
        assert is_licence_allowed(licence), f"{licence!r} should be allowed"


def test_allowlist_rejects_unknown_licence():
    assert not is_licence_allowed("GPL-3.0-only")
    assert not is_licence_allowed("AGPL-3.0")
    assert not is_licence_allowed("LGPL-2.1")
    assert not is_licence_allowed(None)
    assert not is_licence_allowed("")


def test_allowlist_is_case_insensitive():
    assert is_licence_allowed("mit")
    assert is_licence_allowed("Mit")
    assert is_licence_allowed("bsd-3-clause")


def test_installed_sbom_passes_allowlist():
    sbom = generate_sbom()
    violations = check_licence_allowlist(sbom)
    assert violations == [], f"licence allowlist violations: {violations}"


def test_allowed_licences_non_empty():
    assert len(ALLOWED_LICENCES) > 0
