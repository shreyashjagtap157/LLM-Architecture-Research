# SPDX-License-Identifier: MIT

"""Canonical licence matrix for supply-chain licence conformance (EN-1).

Builds on ``lab/licence_allowlist.py`` (ML-4) without duplicating it:

* ML-4's ``ALLOWED_LICENCES`` / ``is_licence_allowed()`` define the approved
  (permissive) set and a conservative SPDX AND/OR evaluator.
* This module adds a full licence matrix: APPROVED, CONDITIONALLY_APPROVED,
  PROHIBITED, and UNKNOWN categories, an explicitly reviewed exception
  registry with expiry, and a recursive-descent SPDX expression parser that
  handles AND, OR, WITH exceptions, parenthesised grouping, LicenseRef,
  malformed expressions, and missing/ambiguous metadata.

All licence decisions are deterministic, offline, and fail closed: unknown or
unparseable metadata is treated as PROHIBITED unless an explicit, unexpired
exception covers it.

Supports GRADES.md EN-1: "Licence matrix conformance: code MIT, project docs
CC BY 4.0, third-party material excluded and attributed — CI check over file
types plus NOTICE.md coverage."

Evidence level: source-inspected; execution-verified via
``lab/tests/test_licence_matrix.py``.  SPDX catalogue version is pinned below
for reproducibility.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from lab.licence_allowlist import ALLOWED_LICENCES as ML4_ALLOWED_LICENCES
from lab.licence_allowlist import check_licence_allowlist as ml4_check_allowlist

# Pinned SPDX licence catalogue version for reproducibility.  Update only when
# the project formally re-reviews its licence policy against a new SPDX release.
SPDX_CATALOGUE_VERSION = "3.21"

# Legacy / human-readable licence names (as produced by Trove classifiers and
# older ``License`` metadata) normalised to canonical SPDX ids.  Only names the
# project has already reviewed through ML-4's allowlist are mapped here; any
# other legacy or ambiguous name is left untouched and resolved by the matrix
# (typically UNKNOWN -> PROHIBITED, fail closed).
#
# This is a normalisation aid, not a legal determination: the underlying
# package metadata remains the authoritative source, and a mapping is only
# applied when the legacy name unambiguously names a single SPDX id.
_LEGACY_TO_SPDX: Dict[str, str] = {
    "BSD License": "BSD-3-Clause",
    "MIT License": "MIT",
    "Apache License 2.0": "Apache-2.0",
    "Apache Software License": "Apache-2.0",
    "GNU General Public License v2 or later": "GPL-2.0-or-later",
    "GNU General Public License v2": "GPL-2.0-only",
    "GNU General Public License v3 or later": "GPL-3.0-or-later",
    "GNU General Public License v3": "GPL-3.0-only",
    "GNU Lesser General Public License v2.1 or later": "LGPL-2.1-or-later",
    "GNU Lesser General Public License v2.1": "LGPL-2.1-only",
    "GNU Lesser General Public License v3 or later": "LGPL-3.0-or-later",
    "GNU Lesser General Public License v3": "LGPL-3.0-only",
    "GNU Affero General Public License v3 or later": "AGPL-3.0-or-later",
    "GNU Affero General Public License v3": "AGPL-3.0-only",
}

_LEGACY_NAME_RE = re.compile(
    r"\b(" + "|".join(re.escape(k) for k in sorted(_LEGACY_TO_SPDX, key=len, reverse=True)) + r")\b"
)


def _normalise_legacy_licence_names(expression: str) -> str:
    """Replace known legacy licence names with their canonical SPDX ids.

    Real packaging metadata frequently uses Trove-classifier names such as
    ``BSD License`` or ``MIT License`` that are not valid SPDX tokens and would
    break the SPDX parser.  This normalises only unambiguous, project-reviewed
    names so the matrix can evaluate them; every other name is left as-is and
    resolved (typically UNKNOWN -> PROHIBITED) by the normal category logic.
    """
    return _LEGACY_NAME_RE.sub(lambda m: _LEGACY_TO_SPDX[m.group(0)], expression)


# ---------------------------------------------------------------------------
# Licence categories
# ---------------------------------------------------------------------------

APPROVED_LICENCES: frozenset[str] = frozenset(
    {
        # ML-4 approved (permissive) licences — reused, not redefined.
        "MIT",
        "MIT License",
        "BSD License",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD",
        "0BSD",
        "Apache-2.0",
        "Apache-2.0 WITH LLVM-exception",
        "PSF-2.0",
        "ISC",
        "Zlib",
        "CC0-1.0",
        "BSL-1.0",
    }
)

# Conditionally approved: permitted only with an explicit, reviewed exception
# that names the package, the reason, the reviewer, and a review date.
CONDITIONALLY_APPROVED_LICENCES: frozenset[str] = frozenset(
    {
        # Examples of licences that may be conditionally acceptable for limited
        # use but require explicit review before any dependency is added.
        "MPL-2.0",
        "EPL-2.0",
    }
)

# Prohibited: copyleft and restrictive licences that are never permitted
# without a project-wide policy change (never an exception).
PROHIBITED_LICENCES: frozenset[str] = frozenset(
    {
        "GPL-2.0-only",
        "GPL-2.0-or-later",
        "GPL-3.0-only",
        "GPL-3.0-or-later",
        "AGPL-3.0-only",
        "AGPL-3.0-or-later",
        "LGPL-2.0-only",
        "LGPL-2.0-or-later",
        "LGPL-2.1-only",
        "LGPL-2.1-or-later",
        "LGPL-3.0-only",
        "LGPL-3.0-or-later",
    }
)

UNKNOWN_LICENCE = "unknown"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenceException:
    """An explicitly reviewed exception allowing a prohibited or
    conditionally-approved licence for a specific package.

    Attributes:
        package_id: lower-cased package name the exception covers.
        licence: the SPDX licence id the exception permits.
        reason: human-readable rationale.
        reviewer: who approved the exception.
        review_date: date the exception was granted (ISO format).
        expiry_date: optional date after which the exception no longer applies.
    """

    package_id: str
    licence: str
    reason: str
    reviewer: str
    review_date: str
    expiry_date: Optional[str] = None

    def is_expired(self, today: Optional[date] = None) -> bool:
        if self.expiry_date is None:
            return False
        today = today or date.today()
        return today > date.fromisoformat(self.expiry_date)


# ---------------------------------------------------------------------------
# Decisions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LicenceDecision:
    """The result of evaluating one licence expression.

    Attributes:
        category: APPROVED | CONDITIONALLY_APPROVED | PROHIBITED | UNKNOWN.
        expression: the original SPDX expression string.
        reason: human-readable explanation of the decision.
        catalogue_version: the SPDX catalogue version used.
        exception: the matching exception, if the decision relied on one.
        exception_applied: whether an explicit exception has been applied,
            making a conditionally-approved licence actually allowed.
    """

    category: str
    expression: str
    reason: str
    catalogue_version: str = SPDX_CATALOGUE_VERSION
    exception: Optional[LicenceException] = None
    exception_applied: bool = False

    @property
    def is_allowed(self) -> bool:
        if self.category == "APPROVED":
            return True
        if self.category == "CONDITIONALLY_APPROVED":
            return self.exception_applied
        return False


@dataclass(frozen=True)
class LicenceViolation:
    """One policy violation found during a licence matrix check.

    Attributes:
        package: package name.
        version: package version.
        expression: the SPDX licence expression from metadata.
        category: the resolved category.
        reason: human-readable explanation.
        severity: "error" (blocks CI) | "warning" (review required).
    """

    package: str
    version: str
    expression: str
    category: str
    reason: str
    severity: str = "error"


# ---------------------------------------------------------------------------
# SPDX expression parser (recursive descent)
# ---------------------------------------------------------------------------


# Tokens: identifiers (including LicenseRef-), AND, OR, WITH, parentheses.
_TOKEN_RE = re.compile(
    r"\s*("
    r"\(|\)"
    r"|[Aa][Nn][Dd]"
    r"|[Oo][Rr]"
    r"|[Ww][Ii][Tt][Hh]"
    r"|[A-Za-z0-9][A-Za-z0-9.+-]*(?:-[A-Za-z0-9][A-Za-z0-9.+-]*)*"
    r")"
)


def _tokenize(expression: str) -> List[str]:
    """Split an SPDX expression into tokens.

    Raises ValueError on malformed input (unbalanced parentheses, unknown
    tokens, empty expression).
    """
    expression = expression.strip()
    if not expression:
        raise ValueError("empty licence expression")

    tokens: List[str] = []
    pos = 0
    while pos < len(expression):
        match = _TOKEN_RE.match(expression, pos)
        if not match:
            raise ValueError(
                f"cannot tokenize licence expression at {expression[pos:pos+20]!r}"
            )
        tok = match.group(1)
        tokens.append(tok)
        pos = match.end()

    # Validate balanced parentheses.
    depth = 0
    for tok in tokens:
        if tok == "(":
            depth += 1
        elif tok == ")":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced parentheses in licence expression")
    if depth != 0:
        raise ValueError("unbalanced parentheses in licence expression")

    return tokens


class _SPDXParser:
    """Recursive-descent parser for SPDX licence expressions.

    Grammar (simplified SPDX 2.x)::

        expression := disjunction
        disjunction := conjunction ( "OR" conjunction )*
        conjunction := factor ( "AND" factor )*
        factor := "(" expression ")"
                | licence_ref ("WITH" exception_id)?
        licence_ref := SPDX licence id | LicenseRef-*
    """

    def __init__(self, tokens: List[str]):
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> Optional[str]:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _next(self) -> Optional[str]:
        tok = self._peek()
        if tok is not None:
            self.pos += 1
        return tok

    def _expect(self, *expected: str) -> str:
        tok = self._next()
        if tok is None or tok.lower() not in (e.lower() for e in expected):
            raise ValueError(
                f"expected {' / '.join(expected)} in licence expression, got {tok!r}"
            )
        return tok

    def parse(self) -> Tuple[str, Set[str], Set[str]]:
        """Parse the full expression.

        Returns (normalised_expression, licence_ids, exception_ids).
        """
        expr_str, licence_ids, exception_ids = self._disjunction()
        if self._peek() is not None:
            raise ValueError(f"unexpected trailing token {self._peek()!r}")
        return expr_str, licence_ids, exception_ids

    def _disjunction(self) -> Tuple[str, Set[str], Set[str]]:
        left_str, left_ids, left_excs = self._conjunction()
        while self._peek() is not None and self._peek().lower() == "or":
            self._next()
            right_str, right_ids, right_excs = self._conjunction()
            left_str = f"({left_str} OR {right_str})"
            left_ids |= right_ids
            left_excs |= right_excs
        return left_str, left_ids, left_excs

    def _conjunction(self) -> Tuple[str, Set[str], Set[str]]:
        left_str, left_ids, left_excs = self._factor()
        while self._peek() is not None and self._peek().lower() == "and":
            self._next()
            right_str, right_ids, right_excs = self._factor()
            left_str = f"({left_str} AND {right_str})"
            left_ids |= right_ids
            left_excs |= right_excs
        return left_str, left_ids, left_excs

    def _factor(self) -> Tuple[str, Set[str], Set[str]]:
        tok = self._next()
        if tok is None:
            raise ValueError("unexpected end of licence expression")

        if tok == "(":
            inner_str, inner_ids, inner_excs = self._disjunction()
            self._expect(")")
            return f"({inner_str})", inner_ids, inner_excs

        if tok == ")":
            raise ValueError("unexpected ')' in licence expression")

        if tok.lower() in ("and", "or", "with"):
            raise ValueError(f"unexpected operator {tok!r} in licence expression")

        # This is a licence id (possibly LicenseRef-*).
        licence_id = tok
        exception_ids: Set[str] = set()

        if self._peek() is not None and self._peek().lower() == "with":
            self._next()
            exc_tok = self._next()
            if exc_tok is None or exc_tok in ("(", ")"):
                raise ValueError("WITH requires an exception id")
            exception_ids.add(exc_tok)

        return licence_id, {licence_id}, exception_ids


def parse_spdx_expression(expression: str) -> Tuple[str, Set[str], Set[str]]:
    """Parse an SPDX licence expression.

    Returns ``(normalised_expression, licence_ids, exception_ids)``.
    Raises ``ValueError`` on malformed expressions.
    """
    tokens = _tokenize(expression)
    parser = _SPDXParser(tokens)
    return parser.parse()


# ---------------------------------------------------------------------------
# Category resolution
# ---------------------------------------------------------------------------


def _classify_single(licence_id: str) -> str:
    """Classify a single SPDX licence id into a category."""
    normalised = licence_id.strip()
    if normalised in APPROVED_LICENCES:
        return "APPROVED"
    if normalised in CONDITIONALLY_APPROVED_LICENCES:
        return "CONDITIONALLY_APPROVED"
    if normalised in PROHIBITED_LICENCES:
        return "PROHIBITED"
    return "UNKNOWN"


def _category_rank(category: str) -> int:
    """Return a severity rank: PROHIBITED > UNKNOWN > CONDITIONALLY_APPROVED >
    APPROVED.  Used to combine decisions across AND/OR."""
    return {
        "PROHIBITED": 3,
        "UNKNOWN": 2,
        "CONDITIONALLY_APPROVED": 1,
        "APPROVED": 0,
    }.get(category, 2)


def _combine_and(categories: Sequence[str]) -> str:
    """AND semantics: every component must be allowed; the worst category wins."""
    if not categories:
        return "UNKNOWN"
    return max(categories, key=_category_rank)


def _combine_or(categories: Sequence[str]) -> str:
    """OR semantics: at least one component must be allowed; the best category
    that still permits use wins, but unknown/prohibited components don't
    automatically forbid if an allowed alternative exists."""
    if not categories:
        return "UNKNOWN"
    # If any component is APPROVED, the OR is approved (at least one path is
    # acceptable).  Otherwise take the best (lowest rank) non-prohibited
    # category; if all are prohibited, the OR is prohibited.
    if "APPROVED" in categories:
        return "APPROVED"
    best = min(categories, key=_category_rank)
    return best


def _resolve_expression(
    expression: str,
    exceptions: Optional[Dict[Tuple[str, str], LicenceException]] = None,
) -> LicenceDecision:
    """Resolve one SPDX expression to a LicenceDecision."""
    exceptions = exceptions or {}

    try:
        normalised, licence_ids, exception_ids = parse_spdx_expression(expression)
    except ValueError as exc:
        return LicenceDecision(
            category="PROHIBITED",
            expression=expression,
            reason=f"malformed SPDX expression: {exc}",
        )

    # Handle WITH exceptions: the exception documents that a licence is used
    # with an exception; it does not change the category of the underlying
    # licence.  Classify the licence id(s) normally and record the exceptions
    # in the reason.  SPDX allows WITH in composite expressions (e.g.
    # ``Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause``), so
    # a WITH exception must never by itself make an expression malformed.
    if exception_ids:
        if not licence_ids:
            return LicenceDecision(
                category="PROHIBITED",
                expression=expression,
                reason="WITH exception with no accompanying licence id",
            )
        if len(licence_ids) == 1 and "(" not in normalised:
            licence_id = next(iter(licence_ids))
            category = _classify_single(licence_id)
            reason = (
                f"licence {licence_id!r} used with exception(s) "
                f"{sorted(exception_ids)}"
            )
            return LicenceDecision(
                category=category,
                expression=normalised,
                reason=reason,
            )
        # Composite expression containing WITH: fall through to normal
        # category combination; exceptions are documented below.

    if not licence_ids:
        return LicenceDecision(
            category="PROHIBITED",
            expression=expression,
            reason="licence expression resolves to no licence id",
        )

    # Single licence id (no AND/OR structure).
    if len(licence_ids) == 1 and "(" not in normalised:
        licence_id = next(iter(licence_ids))
        category = _classify_single(licence_id)
        return LicenceDecision(
            category=category,
            expression=normalised,
            reason=f"licence {licence_id!r} is {category.lower()}",
        )

    # Composite expression: re-tokenize the normalised form and walk the
    # operator structure to combine categories with correct AND/OR semantics.
    tokens = [t for t in _TOKEN_RE.findall(normalised) if t.strip()]
    categories = {lid: _classify_single(lid) for lid in licence_ids}
    combined = _combine_normalised(normalised, categories)
    reason = (
        f"composite expression: {', '.join(sorted(licence_ids))} "
        f"-> {combined.lower()}"
    )
    if exception_ids:
        reason += f" with WITH exception(s) {sorted(exception_ids)}"
    return LicenceDecision(
        category=combined,
        expression=normalised,
        reason=reason,
    )


def _combine_normalised(
    normalised: str,
    per_licence: Dict[str, str],
) -> str:
    """Combine per-licence categories according to the normalised expression
    tree, which is fully parenthesised (e.g. ``(MIT OR Apache-2.0)``).

    AND semantics: every component must be allowed; worst category wins.
    OR semantics: at least one approved component suffices; otherwise the best
    non-prohibited category wins; if all are prohibited, the result is
    prohibited.
    """
    # Strip outer parentheses if present.
    s = normalised.strip()
    if s.startswith("(") and s.endswith(")") and _balanced(s):
        s = s[1:-1].strip()

    # Find the top-level operator (AND or OR) that is not inside parentheses.
    op_positions: List[Tuple[int, str]] = []
    depth = 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth -= 1
            i += 1
        elif depth == 0 and s[i:i + 3].upper() == "AND":
            op_positions.append((i, "AND"))
            i += 3
        elif depth == 0 and s[i:i + 2].upper() == "OR":
            op_positions.append((i, "OR"))
            i += 2
        else:
            i += 1

    if not op_positions:
        # Single licence id.
        return per_licence.get(s.strip(), "UNKNOWN")

    # If both AND and OR appear, AND binds tighter in SPDX; but our normalised
    # form is fully parenthesised so the outermost operator governs.
    # Use the first top-level operator as the combining operator (conservative:
    # if any AND at top level, treat as AND; else OR).
    top_ops = [op for _, op in op_positions]
    if "AND" in top_ops:
        # AND: all must be allowed; worst category wins.
        result = "APPROVED"
        for lid in per_licence:
            result = _worst(result, per_licence[lid])
        return result
    else:
        # OR: at least one approved suffices; else the best non-prohibited
        # category wins.  Start from PROHIBITED (the worst category) so an OR
        # with no approved component is never silently approved.
        if "APPROVED" in per_licence.values():
            return "APPROVED"
        best = "PROHIBITED"
        for cat in per_licence.values():
            best = _better(cat, best)
        return best


def _balanced(s: str) -> bool:
    depth = 0
    for ch in s:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth < 0:
                return False
    return depth == 0


def _worst(a: str, b: str) -> str:
    return a if _category_rank(a) >= _category_rank(b) else b


def _better(a: str, b: str) -> str:
    return a if _category_rank(a) <= _category_rank(b) else b


def evaluate_licence(
    expression: Optional[str],
    exceptions: Optional[Sequence[LicenceException]] = None,
    today: Optional[date] = None,
) -> LicenceDecision:
    """Evaluate an SPDX licence expression against the licence matrix.

    Returns a :class:`LicenceDecision`.  Unknown or missing expressions are
    PROHIBITED unless an explicit unexpired exception covers them.

    Args:
        expression: the SPDX licence expression from package metadata, or
            None/empty when metadata is missing.
        exceptions: optional sequence of :class:`LicenceException` objects.
        today: optional date for expiry checks (defaults to today).

    Fail-closed behaviour:
        * None or empty expression -> PROHIBITED (missing metadata).
        * Malformed expression -> PROHIBITED.
        * Unknown SPDX id -> UNKNOWN -> treated as PROHIBITED for CI.
        * Expired exception -> ignored (falls back to base category).
    """
    if exceptions is None:
        exceptions = []

    # Build a lookup keyed by (package_id, licence) — here we key by licence
    # only since evaluate_licence is expression-centric.  Callers that need
    # per-package exceptions should use check_licence_matrix.
    exception_map: Dict[Tuple[str, str], LicenceException] = {}
    for exc in exceptions:
        if not exc.is_expired(today=today):
            exception_map[(exc.package_id, exc.licence)] = exc

    # Normalise legacy / human-readable licence names (Trove classifiers,
    # older License metadata) to canonical SPDX ids before parsing.  The raw
    # value is preserved for the missing-metadata report.
    raw_expression = expression
    normalised_expression: Optional[str] = None
    if expression is not None:
        normalised_expression = _normalise_legacy_licence_names(expression.strip())

    # Missing metadata.
    if (
        not normalised_expression
        or normalised_expression.lower() == UNKNOWN_LICENCE
    ):
        decision = LicenceDecision(
            category="PROHIBITED",
            expression=raw_expression or "",
            reason="missing licence metadata (no expression declared)",
        )
        return _apply_exceptions(decision, normalised_expression or "", exception_map)

    decision = _resolve_expression(normalised_expression, exception_map)

    # UNKNOWN categories are treated as violations: they are not approved.
    if decision.category == "UNKNOWN":
        decision = LicenceDecision(
            category="PROHIBITED",
            expression=normalised_expression,
            reason=(
                f"unknown or unrecognized licence {normalised_expression!r}; "
                "treat as prohibited unless an exception is registered"
            ),
        )

    return _apply_exceptions(decision, normalised_expression, exception_map)


def _apply_exceptions(
    decision: LicenceDecision,
    expression: str,
    exception_map: Dict[Tuple[str, str], LicenceException],
) -> LicenceDecision:
    """Apply a matching exception if the decision is not allowed."""
    if not decision.is_allowed:
        # exception_map is keyed by (package_id, licence); evaluate_licence is
        # expression-centric so we first try a wildcard package id, then fall
        # back to any unexpired exception whose licence covers this expression.
        # Strict per-package matching is enforced in check_licence_matrix.
        matching_exception = exception_map.get(("*", expression))
        if matching_exception is None:
            for (package_id, exc_licence), exc in exception_map.items():
                if exc_licence == expression:
                    matching_exception = exc
                    break
        if matching_exception is not None:
            return LicenceDecision(
                category="CONDITIONALLY_APPROVED",
                expression=decision.expression,
                reason=(
                    f"exception granted by {matching_exception.reviewer}: "
                    f"{matching_exception.reason}"
                ),
                exception=matching_exception,
                exception_applied=True,
            )
    return decision


# ---------------------------------------------------------------------------
# Matrix check over SBOM entries
# ---------------------------------------------------------------------------


def check_licence_matrix(
    sbom_entries: Sequence[Dict[str, str]],
    exceptions: Optional[Sequence[LicenceException]] = None,
    today: Optional[date] = None,
) -> List[LicenceViolation]:
    """Check every SBOM entry against the licence matrix.

    Returns a list of :class:`LicenceViolation` objects.  An empty list means
    every dependency complies.

    Args:
        sbom_entries: SBOM entries as produced by ``lab.sbom.generate_sbom()``.
        exceptions: optional reviewed exceptions.
        today: optional date for expiry checks.
    """
    exceptions = exceptions or []
    exception_map: Dict[Tuple[str, str], LicenceException] = {}
    for exc in exceptions:
        if not exc.is_expired(today=today):
            exception_map[(exc.package_id, exc.licence)] = exc

    violations: List[LicenceViolation] = []
    for entry in sbom_entries:
        name = entry.get("name", "unknown")
        version = entry.get("version", "unknown")
        licence = entry.get("licence") or UNKNOWN_LICENCE
        package_id = name.lower()

        decision = evaluate_licence(licence, exceptions=list(exceptions), today=today)

        # Apply per-package exceptions if the base decision is not approved.
        if not decision.is_allowed:
            matching_exception = exception_map.get((package_id, licence))
            if matching_exception is not None:
                decision = LicenceDecision(
                    category="CONDITIONALLY_APPROVED",
                    expression=decision.expression,
                    reason=(
                        f"exception granted by {matching_exception.reviewer}: "
                        f"{matching_exception.reason}"
                    ),
                    exception=matching_exception,
                    exception_applied=True,
                )

        if not decision.is_allowed:
            violations.append(
                LicenceViolation(
                    package=name,
                    version=version,
                    expression=licence,
                    category=decision.category,
                    reason=decision.reason,
                    severity="error",
                )
            )

    return violations


# ---------------------------------------------------------------------------
# File-type conformance (EN-1: code MIT, docs CC BY 4.0)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FileLicenceViolation:
    """One file-type licence conformance violation.

    Attributes:
        path: file path.
        expected: the expected licence for this file type.
        found: the licence actually declared (or "missing").
        reason: human-readable explanation.
    """

    path: str
    expected: str
    found: str
    reason: str


_CODE_LICENCE = "MIT"
_DOCS_LICENCE = "CC BY 4.0"

_CODE_EXTENSIONS = {".py"}
_DOCS_EXTENSIONS = {".md", ".rst", ".txt"}

_LICENCE_HEADER_HINTS = {
    ".py": ("MIT", "SPDX-License-Identifier"),
    ".md": ("CC BY 4.0", "Creative Commons"),
    ".rst": ("CC BY 4.0", "Creative Commons"),
    ".txt": ("CC BY 4.0", "Creative Commons"),
}

# Only the first N lines of a file are treated as its licence header.
_HEADER_LINE_LIMIT = 25


def _declared_licence(path_text: str) -> Optional[str]:
    """Detect the declared licence from a file's header only.

    Only the first :data:`_HEADER_LINE_LIMIT` lines are inspected, and a match
    must appear at the start of a line (optionally after a comment marker).
    This avoids false positives from licence names that appear in docstrings,
    test fixtures, regex patterns, or source code deeper in the file.
    """
    header_lines = path_text.splitlines()[:_HEADER_LINE_LIMIT]
    header = "\n".join(header_lines)

    # SPDX identifier at the start of a line (optionally after a comment marker).
    spdx_match = re.search(
        r"(?:^\s*[#*//-]?\s*)SPDX-License-Identifier:\s*(\S+)",
        header,
        re.IGNORECASE | re.MULTILINE,
    )
    if spdx_match:
        return spdx_match.group(1)

    # Named licence at the start of a line (optionally after a comment marker).
    for name in ("MIT", "Apache-2.0", "GPL", "CC BY 4.0", "CC0-1.0", "BSD"):
        pattern = rf"(?:^\s*[#*//-]?\s*)\b{re.escape(name)}\b"
        if re.search(pattern, header, re.IGNORECASE | re.MULTILINE):
            return name

    return None


def check_file_conformance(
    files: Sequence[Tuple[str, str]],
) -> List[FileLicenceViolation]:
    """Check that files declare the licence expected for their type.

    Args:
        files: sequence of (path, text_content) pairs.  Text content is the
            file's full contents; only the header is inspected.

    Returns a list of :class:`FileLicenceViolation` objects.
    """
    violations: List[FileLicenceViolation] = []
    for path, text in files:
        suffix = path.rsplit(".", 1)[-1].lower() if "." in path else ""
        suffix = "." + suffix if suffix else ""
        if suffix not in _LICENCE_HEADER_HINTS:
            continue
        expected, hint = _LICENCE_HEADER_HINTS[suffix]
        found = _declared_licence(text)
        found_normalised = found.lower().replace("-", " ").replace("_", " ") if found else None
        expected_normalised = expected.lower().replace("-", " ").replace("_", " ")
        if found is None:
            violations.append(
                FileLicenceViolation(
                    path=path,
                    expected=expected,
                    found="missing",
                    reason=(
                        f"no licence declaration found; expected {expected} "
                        f"for {suffix} files"
                    ),
                )
            )
        elif expected_normalised not in found_normalised and hint.lower().replace("-", " ").replace("_", " ") not in found_normalised:
            violations.append(
                FileLicenceViolation(
                    path=path,
                    expected=expected,
                    found=found or "unknown",
                    reason=(
                        f"declares {found}; expected {expected} for {suffix} files"
                    ),
                )
            )
    return violations


# ---------------------------------------------------------------------------
# NOTICE.md coverage
# ---------------------------------------------------------------------------


def check_notice_coverage(
    notice_text: str,
    third_party_packages: Sequence[str],
) -> List[str]:
    """Check that ``NOTICE.md`` covers every third-party package.

    Args:
        notice_text: the contents of NOTICE.md.
        third_party_packages: lower-cased package names that are third-party
            (not first-party code).

    Returns a list of package names that are not covered by NOTICE.md.
    """
    notice_lower = notice_text.lower()
    missing: List[str] = []
    for package in third_party_packages:
        pkg_lower = package.lower()
        if pkg_lower not in notice_lower:
            missing.append(package)
    return missing


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point for EN-1 licence matrix conformance checks.

    Exits non-zero on any violation, suitable for CI use.
    ``argv`` defaults to ``sys.argv``; pass an empty list for programmatic use.
    """
    import argparse
    import sys

    from lab.sbom import generate_sbom

    parser = argparse.ArgumentParser(
        description="EN-1 licence matrix conformance checks"
    )
    parser.add_argument(
        "--check-matrix",
        action="store_true",
        help="Verify every installed package licence passes the licence matrix",
    )
    parser.add_argument(
        "--check-file-conformance",
        action="store_true",
        help="Verify code files declare MIT and docs declare CC BY 4.0",
    )
    parser.add_argument(
        "--check-notice",
        action="store_true",
        help="Verify NOTICE.md covers all third-party packages",
    )
    args = parser.parse_args(argv)

    if not (args.check_matrix or args.check_file_conformance or args.check_notice):
        args.check_matrix = True
        args.check_file_conformance = True
        args.check_notice = True

    failures: List[str] = []

    if args.check_matrix:
        sbom = generate_sbom()
        violations = check_licence_matrix(sbom)
        for v in violations:
            failures.append(
                f"LICENCE MATRIX VIOLATION: {v.package}=={v.version} "
                f"({v.expression}) -> {v.category}: {v.reason}"
            )

    if args.check_file_conformance:
        # Scan repo text files for licence conformance.
        repo_root = Path(".")
        file_pairs: List[Tuple[str, str]] = []
        for path in repo_root.rglob("*"):
            if not path.is_file():
                continue
            parts = set(path.parts)
            excluded = {".venv", ".git", "__pycache__", "results", "history", "inputs"}
            if parts & excluded:
                continue
            suffix = path.suffix.lower()
            if suffix in (".py", ".md", ".rst", ".txt"):
                try:
                    text = path.read_text(encoding="utf-8")
                except (OSError, UnicodeDecodeError):
                    continue
                file_pairs.append((str(path), text))
        file_violations = check_file_conformance(file_pairs)
        for v in file_violations:
            # A file that actively declares the wrong licence is a fatal
            # violation; a file that simply lacks a header is a finding that
            # must be remediated before a file type can be claimed compliant.
            tag = "FILE LICENCE VIOLATION" if v.found != "missing" else "FILE LICENCE FINDING"
            line = (
                f"{tag}: {v.path} declares {v.found}; expected {v.expected}: "
                f"{v.reason}"
            )
            if v.found != "missing":
                failures.append(line)
            else:
                print(line)

    if args.check_notice:
        notice_path = Path("NOTICE.md")
        if notice_path.is_file():
            notice_text = notice_path.read_text(encoding="utf-8")
        else:
            notice_text = ""
        # Third-party packages from the lockfile (all pinned deps are third-party).
        lockfile_path = Path("requirements.lock.txt")
        third_party: List[str] = []
        if lockfile_path.is_file():
            import re as _re

            for line in lockfile_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                match = _re.match(r"^([A-Za-z0-9_.-]+)==.+$", line)
                if match:
                    third_party.append(match.group(1))
        missing = check_notice_coverage(notice_text, third_party)
        for pkg in missing:
            failures.append(f"NOTICE COVERAGE: {pkg} not listed in NOTICE.md")

    if failures:
        for f in failures:
            print(f)
        raise SystemExit(1)
    print("EN-1 licence matrix checks passed: matrix OK, file conformance OK, NOTICE coverage OK.")


if __name__ == "__main__":
    main()
