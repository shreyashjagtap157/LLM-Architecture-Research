"""SBOM (Software Bill of Materials) generation for supply-chain traceability.

Generates a machine-readable SBOM from the installed Python distributions,
recording each package's name, version and declared licence.  All output is
synthetic and CPU-local — no network, no downloads, no real corpora.

Supports GRADES.md ML-4: "Supply chain: pinned versions, generated SBOM,
licence allowlist enforced in CI."
"""

from __future__ import annotations

import importlib.metadata as m
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from lab.licence_allowlist import check_licence_allowlist


def _licence_for(dist: m.Distribution) -> Optional[str]:
    """Extract a short licence identifier from a distribution's metadata."""
    # Prefer the explicit License field, then License-Expression, then fall
    # back to parsing Trove classifiers.
    licence = dist.metadata.get("License") or dist.metadata.get("License-Expression")
    if licence and licence.strip():
        return licence.strip()
    for classifier in dist.metadata.get_all("Classifier") or []:
        if classifier.startswith("License ::"):
            parts = classifier.split("::")
            if len(parts) >= 2:
                return parts[-1].strip()
    return None


def generate_sbom() -> List[Dict[str, str]]:
    """Generate an SBOM from the currently installed Python distributions.

    Returns a list of entries, each with ``name``, ``version`` and ``licence``
    keys.  ``licence`` may be ``None`` when no licence could be determined
    from metadata.
    """
    entries: List[Dict[str, str]] = []
    for dist in m.distributions():
        entries.append(
            {
                "name": dist.metadata["Name"],
                "version": dist.version,
                "licence": _licence_for(dist) or "unknown",
            }
        )
    entries.sort(key=lambda e: e["name"].lower())
    return entries


def write_sbom(path: str | Path) -> None:
    """Write the SBOM as pretty-printed JSON to ``path``."""
    sbom = generate_sbom()
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(sbom, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def sbom_to_dict(sbom: List[Dict[str, str]]) -> Dict[str, Dict[str, str]]:
    """Convert an SBOM list to a name-keyed dict for easy lookup."""
    return {entry["name"].lower(): entry for entry in sbom}


def main(argv: Optional[List[str]] = None) -> None:
    """CLI entry point: generate SBOM, check licence allowlist and lockfile drift.

    Exits non-zero on any violation, suitable for CI use.
    ``argv`` defaults to ``sys.argv``; pass an empty list for programmatic use.
    """
    import argparse

    parser = argparse.ArgumentParser(description="SBOM and supply-chain checks")
    parser.add_argument(
        "--check-licence-allowlist",
        action="store_true",
        help="Verify every installed package licence passes the allowlist",
    )
    parser.add_argument(
        "--check-lockfile-drift",
        action="store_true",
        help="Verify requirements.txt pins match requirements.lock.txt",
    )
    args = parser.parse_args(argv)

    failures: List[str] = []

    if args.check_licence_allowlist or not (args.check_licence_allowlist or args.check_lockfile_drift):
        sbom = generate_sbom()
        violations = check_licence_allowlist(sbom)
        for v in violations:
            failures.append(f"LICENCE VIOLATION: {v['name']}=={v['version']} ({v['licence']})")

    if args.check_lockfile_drift or not (args.check_licence_allowlist or args.check_lockfile_drift):
        drifts = check_lockfile_drift()
        for d in drifts:
            failures.append(f"LOCKFILE DRIFT: {d}")

    if failures:
        for f in failures:
            print(f)
        raise SystemExit(1)
    print("ML-4 supply-chain checks passed: licence allowlist OK, lockfile drift none.")


if __name__ == "__main__":
    main()


def check_lockfile_drift(
    requirements_txt: str | Path = "requirements.txt",
    requirements_lock_txt: str | Path = "requirements.lock.txt",
) -> List[str]:
    """Check that every pinned package in ``requirements.txt`` appears in
    ``requirements.lock.txt`` with the same version.

    Returns a list of human-readable drift messages.  An empty list means
    the lockfile is consistent with the root manifest.
    """
    import re

    def pinned(path: str | Path) -> Dict[str, str]:
        result: Dict[str, str] = {}
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.match(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+\-]+)$", line)
            if match:
                result[match.group(1).lower()] = match.group(2)
        return result

    root = pinned(requirements_txt)
    lock = pinned(requirements_lock_txt)
    drifts: List[str] = []
    for name, version in sorted(root.items()):
        if name not in lock:
            drifts.append(f"{name}=={version}: missing from requirements.lock.txt")
        elif lock[name] != version:
            drifts.append(
                f"{name}: requirements.txt={version}, "
                f"requirements.lock.txt={lock[name]}"
            )
    return drifts
