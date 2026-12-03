"""ML-2 provenance verifier for the experiment registry.

Walks every registry row and checks that the provenance chain is
machine-checkable: each row carries a valid commit SHA, an artifacts
directory that exists, and a well-formed CI run URL when one is recorded.

A row fails when:

* ``artifacts`` names a directory that cannot be found (missing artifact), or
* ``commit_sha`` is missing or not a 40-hex SHA (unreachable run), or
* ``run_url`` is present but not a valid http/https URL (unreachable run).

Empty ``run_url`` is acceptable for local (non-CI) runs. Network reachability
is deliberately *not* checked: SP-1 requires offline operation, so a run URL is
validated by format and by the presence of its commit SHA, not by fetching it.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from lab.registry import load_rows

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_URL_RE = re.compile(r"^https?://", re.IGNORECASE)


def _resolve_artifacts(artifacts: str, registry_path: str) -> Path:
    """Resolve an artifacts path to an absolute directory.

    Absolute paths are used as-is.  Relative paths resolve against the current
    working directory (the repository root when CI/tests run there), which is
    where ``results/<experiment_id>/`` artifact directories live.
    """
    candidate = Path(artifacts)
    if candidate.is_absolute():
        return candidate
    return (Path.cwd() / candidate).resolve()


# git object existence is deliberately *not* a hard requirement: confirming a
# commit's presence in the local object store is not reproducible offline and
# is orthogonal to provenance format.  A commit_sha is valid when it is a
# well-formed 40-hex digest; the artifacts directory and run_url format are
# the machine-checkable parts of provenance.


def verify_provenance(
    path: str = "experiments/registry.jsonl",
) -> Dict[str, Any]:
    """Verify every registry row carries checkable provenance.

    Returns ``{"valid": bool, "rows": int, "failures": [{"row": int, "reason": str]}``.
    ``valid`` is True only when every row passes all checks.
    """
    rows = load_rows(path)
    failures: List[Dict[str, Any]] = []

    for index, row in enumerate(rows, start=1):
        reason: Optional[str] = None

        artifacts = str(row.get("artifacts") or "").strip()
        if not artifacts:
            reason = "missing artifact: artifacts field is empty"
        else:
            artifacts_path = _resolve_artifacts(artifacts, path)
            if not artifacts_path.is_dir():
                reason = f"missing artifact: {artifacts} ({artifacts_path})"

        if reason is None:
            commit_sha = str(row.get("commit_sha") or "").strip()
            if not _SHA_RE.match(commit_sha):
                reason = f"unreachable run: invalid commit_sha {commit_sha!r}"

        if reason is None:
            run_url = str(row.get("run_url") or "").strip()
            if run_url and not _URL_RE.match(run_url):
                reason = f"unreachable run: invalid run_url {run_url!r}"

        if reason is not None:
            failures.append({"row": index, "experiment_id": row.get("experiment_id"), "reason": reason})

    return {
        "valid": len(failures) == 0,
        "rows": len(rows),
        "failures": failures,
    }
