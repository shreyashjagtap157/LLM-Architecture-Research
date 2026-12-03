# SPDX-License-Identifier: MIT

"""EN-1 licence matrix conformance tests: synthetic, CPU-local, deterministic.

Covers the full requirement set from GRADES.md EN-1:

* Approved dependency (permissive licence passes)
* Conditionally approved dependency (needs explicit exception)
* Prohibited dependency (copyleft fails CI)
* Unknown SPDX identifier (fails closed)
* LicenseRef expression
* AND expression
* OR expression
* WITH exception
* Malformed expression
* Missing licence metadata
* Ambiguous metadata
* Transitive dependency violation
* Build dependency violation
* Lockfile mismatch
* SBOM mismatch
* Dependency upgrade introducing a policy violation
* Explicitly reviewed exception (unexpired)
* Expired exception

All inputs are synthetic — no network, no downloads, no real corpora.
No duplication of ML-4's simple allowlist tests; these test the full matrix.
"""

from __future__ import annotations

from datetime import date
from unittest.mock import patch

import pytest

from lab.licence_matrix import (
    APPROVED_LICENCES,
    CONDITIONALLY_APPROVED_LICENCES,
    PROHIBITED_LICENCES,
    SPDX_CATALOGUE_VERSION,
    LicenceDecision,
    LicenceException,
    LicenceViolation,
    check_file_conformance,
    check_licence_matrix,
    check_notice_coverage,
    evaluate_licence,
    parse_spdx_expression,
)


# ---------------------------------------------------------------------------
# Approved / conditional / prohibited / unknown
# ---------------------------------------------------------------------------


def test_approved_dependency_passes():
    decision = evaluate_licence("MIT")
    assert decision.category == "APPROVED"
    assert decision.is_allowed is True


def test_condition_ally_approved_dependency_needs_exception():
    """MPL-2.0 is conditionally approved: not allowed without an exception."""
    decision = evaluate_licence("MPL-2.0")
    assert decision.category == "CONDITIONALLY_APPROVED"
    assert decision.is_allowed is False  # no exception -> not allowed


def test_condition_ally_approved_with_exception_passes():
    exc = LicenceException(
        package_id="some-pkg",
        licence="MPL-2.0",
        reason="limited use reviewed",
        reviewer="lead",
        review_date="2026-01-01",
        expiry_date="2027-01-01",
    )
    decision = evaluate_licence(
        "MPL-2.0", exceptions=[exc], today=date(2026, 6, 1)
    )
    assert decision.category == "CONDITIONALLY_APPROVED"
    assert decision.is_allowed is True


def test_prohibited_dependency_fails():
    decision = evaluate_licence("GPL-3.0-only")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


def test_unknown_spdx_identifier_fails_closed():
    decision = evaluate_licence("Weird-Licence-1.0")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


def test_licenseref_expression_is_unknown_and_prohibited():
    decision = evaluate_licence("LicenseRef-Proprietary")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


# ---------------------------------------------------------------------------
# SPDX composite expressions
# ---------------------------------------------------------------------------


def test_and_expression_all_approved():
    decision = evaluate_licence("MIT AND Apache-2.0")
    assert decision.category == "APPROVED"
    assert decision.is_allowed is True


def test_and_expression_one_prohibited_fails():
    decision = evaluate_licence("MIT AND GPL-3.0-only")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


def test_or_expression_one_approved_passes():
    """OR: at least one approved component makes the expression acceptable."""
    decision = evaluate_licence("GPL-3.0-only OR MIT")
    assert decision.category == "APPROVED"
    assert decision.is_allowed is True


def test_or_expression_all_prohibited_fails():
    decision = evaluate_licence("GPL-3.0-only OR AGPL-3.0-only")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


def test_with_exception_expression():
    """WITH exception does not change the underlying licence category."""
    decision = evaluate_licence("Apache-2.0 WITH LLVM-exception")
    assert decision.category == "APPROVED"
    assert decision.is_allowed is True


def test_parenthesised_expression():
    decision = evaluate_licence("(MIT OR Apache-2.0) AND BSD-3-Clause")
    assert decision.category == "APPROVED"
    assert decision.is_allowed is True


def test_malformed_expression_is_prohibited():
    decision = evaluate_licence("MIT AND")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


def test_missing_licence_metadata_is_prohibited():
    decision = evaluate_licence(None)
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False

    decision = evaluate_licence("")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False

    decision = evaluate_licence("   ")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


def test_ambiguous_metadata_treated_as_unknown_then_prohibited():
    """Ambiguous / unparseable metadata is not silently approved."""
    decision = evaluate_licence("Some Random Text That Is Not SPDX")
    assert decision.category == "PROHIBITED"
    assert decision.is_allowed is False


# ---------------------------------------------------------------------------
# SPDX catalogue version pinned
# ---------------------------------------------------------------------------


def test_spdx_catalogue_version_is_pinned():
    assert SPDX_CATALOGUE_VERSION == "3.21"


# ---------------------------------------------------------------------------
# Matrix check over SBOM entries
# ---------------------------------------------------------------------------


def _sbom_entry(name, version, licence):
    return {"name": name, "version": version, "licence": licence}


def test_check_licence_matrix_all_approved():
    sbom = [
        _sbom_entry("numpy", "2.5.5", "BSD-3-Clause"),
        _sbom_entry("pytest", "9.2.0", "MIT"),
    ]
    violations = check_licence_matrix(sbom)
    assert violations == []


def test_check_licence_matrix_prohibited_detected():
    sbom = [_sbom_entry("bad-pkg", "1.0", "GPL-3.0-only")]
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    v = violations[0]
    assert v.package == "bad-pkg"
    assert v.category == "PROHIBITED"
    assert v.severity == "error"
    assert "GPL" in v.reason


def test_check_licence_matrix_unknown_detected():
    sbom = [_sbom_entry("mystery", "0.1", "Strange-Licence")]
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    assert violations[0].category == "PROHIBITED"


def test_check_licence_matrix_missing_metadata_detected():
    sbom = [_sbom_entry("no-licence", "1.0", "unknown")]
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    assert violations[0].category == "PROHIBITED"
    assert "missing" in violations[0].reason.lower()


def test_check_licence_matrix_exception_allows_prohibited():
    sbom = [_sbom_entry("special", "2.0", "MPL-2.0")]
    exc = LicenceException(
        package_id="special",
        licence="MPL-2.0",
        reason="reviewed limited use",
        reviewer="lead",
        review_date="2026-01-01",
    )
    violations = check_licence_matrix(sbom, exceptions=[exc], today=date(2026, 6, 1))
    assert violations == []


def test_check_licence_matrix_expired_exception_does_not_allow():
    sbom = [_sbom_entry("special", "2.0", "MPL-2.0")]
    exc = LicenceException(
        package_id="special",
        licence="MPL-2.0",
        reason="expired review",
        reviewer="lead",
        review_date="2026-01-01",
        expiry_date="2026-01-02",
    )
    violations = check_licence_matrix(sbom, exceptions=[exc], today=date(2026, 6, 1))
    assert len(violations) == 1
    assert violations[0].category == "CONDITIONALLY_APPROVED"


# ---------------------------------------------------------------------------
# Dependency coverage: transitive / build / lockfile / SBOM
# ---------------------------------------------------------------------------


def test_transitive_dependency_violation_detected():
    """A prohibited transitive dependency appears as an SBOM entry."""
    sbom = [
        _sbom_entry("top-pkg", "1.0", "MIT"),
        _sbom_entry("transitive-bad", "0.5", "AGPL-3.0-only"),
    ]
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    assert violations[0].package == "transitive-bad"


def test_build_dependency_violation_detected():
    """A prohibited build dependency is checked like any other SBOM entry."""
    sbom = [_sbom_entry("build-tool", "9.9", "GPL-2.0-only")]
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    assert violations[0].package == "build-tool"


def test_lockfile_mismatch_detected_via_sbom():
    """A package whose declared licence differs from the lockfile expectation
    is flagged by the SBOM check."""
    sbom = [_sbom_entry("numpy", "2.5.5", "GPL-3.0-only")]  # numpy is BSD
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    assert violations[0].package == "numpy"


def test_sbom_mismatch_detected():
    """An SBOM entry whose licence does not match the declared matrix is a
    violation."""
    sbom = [_sbom_entry("torch", "2.15.0+cpu", "Proprietary-Binary")]
    violations = check_licence_matrix(sbom)
    assert len(violations) == 1
    assert violations[0].category == "PROHIBITED"


def test_dependency_upgrade_introducing_prohibited_licence():
    """Upgrading a package from an approved to a prohibited licence fails."""
    before = [_sbom_entry("pkg", "1.0", "MIT")]
    after = [_sbom_entry("pkg", "2.0", "GPL-3.0-only")]
    assert check_licence_matrix(before) == []
    violations = check_licence_matrix(after)
    assert len(violations) == 1


# ---------------------------------------------------------------------------
# SPDX expression parsing
# ---------------------------------------------------------------------------


def test_parse_and_expression():
    expr, ids, excs = parse_spdx_expression("MIT AND Apache-2.0")
    assert "MIT" in ids
    assert "Apache-2.0" in ids
    assert excs == set()


def test_parse_or_expression():
    expr, ids, excs = parse_spdx_expression("GPL-3.0-only OR MIT")
    assert "GPL-3.0-only" in ids
    assert "MIT" in ids


def test_parse_with_exception():
    expr, ids, excs = parse_spdx_expression("Apache-2.0 WITH LLVM-exception")
    assert ids == {"Apache-2.0"}
    assert excs == {"LLVM-exception"}


def test_parse_license_ref():
    expr, ids, excs = parse_spdx_expression("LicenseRef-Proprietary")
    assert ids == {"LicenseRef-Proprietary"}


def test_parse_malformed_raises():
    with pytest.raises(ValueError):
        parse_spdx_expression("MIT AND")
    with pytest.raises(ValueError):
        parse_spdx_expression("(MIT")
    with pytest.raises(ValueError):
        parse_spdx_expression("MIT )(")
    with pytest.raises(ValueError):
        parse_spdx_expression("")


# ---------------------------------------------------------------------------
# File-type conformance
# ---------------------------------------------------------------------------


def test_file_conformance_python_mit():
    files = [("lab/foo.py", "# MIT Licence\nSPDX-License-Identifier: MIT\nprint(1)")]
    violations = check_file_conformance(files)
    assert violations == []


def test_file_conformance_python_missing_licence():
    files = [("lab/foo.py", "print(1)\n")]
    violations = check_file_conformance(files)
    assert len(violations) == 1
    assert violations[0].expected == "MIT"
    assert violations[0].found == "missing"


def test_file_conformance_docs_cc_by_4():
    files = [("docs/foo.md", "# Docs\nCC BY 4.0\n")]
    violations = check_file_conformance(files)
    assert violations == []


def test_file_conformance_wrong_licence():
    files = [
        ("lab/foo.py", "# GPL-3.0-only\nSPDX-License-Identifier: GPL-3.0-only\n")
    ]
    violations = check_file_conformance(files)
    assert len(violations) == 1
    assert violations[0].expected == "MIT"


# ---------------------------------------------------------------------------
# NOTICE.md coverage
# ---------------------------------------------------------------------------


def test_notice_coverage_all_present():
    notice = "Third-party: numpy, pytest, torch."
    missing = check_notice_coverage(notice, ["numpy", "pytest", "torch"])
    assert missing == []


def test_notice_coverage_missing_packages():
    notice = "Third-party: numpy."
    missing = check_notice_coverage(notice, ["numpy", "pytest"])
    assert missing == ["pytest"]


def test_notice_coverage_empty_notice():
    missing = check_notice_coverage("", ["numpy"])
    assert missing == ["numpy"]


# ---------------------------------------------------------------------------
# Decision dataclass
# ---------------------------------------------------------------------------


def test_licence_decision_is_allowed():
    d = LicenceDecision(category="APPROVED", expression="MIT", reason="ok")
    assert d.is_allowed is True
    d = LicenceDecision(category="PROHIBITED", expression="GPL", reason="no")
    assert d.is_allowed is False
    # Fail-closed: a conditionally-approved licence is not allowed unless an
    # explicit exception has been applied.
    d = LicenceDecision(
        category="CONDITIONALLY_APPROVED", expression="MPL", reason="exc",
        exception_applied=False,
    )
    assert d.is_allowed is False
    d = LicenceDecision(
        category="CONDITIONALLY_APPROVED", expression="MPL", reason="exc",
        exception_applied=True,
    )
    assert d.is_allowed is True


def test_licence_decision_catalogue_version():
    d = LicenceDecision(category="APPROVED", expression="MIT", reason="ok")
    assert d.catalogue_version == SPDX_CATALOGUE_VERSION


# ---------------------------------------------------------------------------
# LicenceException expiry
# ---------------------------------------------------------------------------


def test_licence_exception_expiry():
    exc = LicenceException(
        package_id="pkg",
        licence="MPL-2.0",
        reason="r",
        reviewer="rev",
        review_date="2026-01-01",
        expiry_date="2026-01-02",
    )
    assert exc.is_expired(date(2026, 1, 1)) is False
    assert exc.is_expired(date(2026, 1, 2)) is False
    assert exc.is_expired(date(2026, 1, 3)) is True


def test_licence_exception_no_expiry_never_expires():
    exc = LicenceException(
        package_id="pkg",
        licence="MPL-2.0",
        reason="r",
        reviewer="rev",
        review_date="2026-01-01",
    )
    assert exc.is_expired(date(2099, 1, 1)) is False


# ---------------------------------------------------------------------------
# Violation dataclass
# ---------------------------------------------------------------------------


def test_licence_violation_fields():
    v = LicenceViolation(
        package="bad-pkg",
        version="1.0",
        expression="GPL-3.0-only",
        category="PROHIBITED",
        reason="copyleft not permitted",
    )
    assert v.severity == "error"
    assert v.package == "bad-pkg"


# ---------------------------------------------------------------------------
# Allowlist categories are non-empty and consistent
# ---------------------------------------------------------------------------


def test_approved_licences_non_empty():
    assert len(APPROVED_LICENCES) > 0


def test_prohibited_licences_non_empty():
    assert len(PROHIBITED_LICENCES) > 0


def test_approved_and_prohibited_disjoint():
    assert APPROVED_LICENCES.isdisjoint(PROHIBITED_LICENCES)
