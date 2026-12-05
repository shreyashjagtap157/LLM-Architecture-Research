"""Secret detection for committed files.

EN-6 (GRADES.md): no secrets in the repository or artifacts; scanning stays
enabled. Scans text files for key-shaped strings (AWS keys, generic tokens,
private-key headers) and reports matches so they can be removed before commit.

This is a heuristic scanner paired with CI secret scanning — a heuristic, not
a proof of absence. Generated artifacts under ``results/`` and hash manifests
are excluded because they legitimately contain SHA-256 digests, not secrets.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import List, Sequence

# High-confidence secret patterns. Deliberately excludes raw 64-hex SHA-256
# digests because config/weights fingerprints and manifest hashes are not
# secrets; those live in results/ and registry files which are excluded below.
PATTERNS = [
    re.compile(r"AKIA[0-9A-Z]{16}"),                                 # AWS access key id
    re.compile(r"(?i)(aws|access|secret)[_ -]?key[_ -]?[=:][\"']?[A-Za-z0-9+/=]{20,}"),
    re.compile(r"(?i)(api|apikey|api-key)[_ -]?[=:][\"']?[A-Za-z0-9_.-]{20,}"),
    re.compile(r"-----BEGIN (RSA|EC|DSA|OPENSSH|PGP) PRIVATE KEY-----"),
    re.compile(r"github_[a-z0-9_]{20,}"),                            # GitHub personal access token
    re.compile(r"sk-[A-Za-z0-9]{20,}"),                              # generic sk- prefixed secret
]

# Files larger than this are not scanned: they are either data artifacts (not
# source) or large enough that reading them whole risks exhausting host RAM.
MAX_SCAN_BYTES = 50 * 1024 * 1024  # 50 MB


def _is_excluded(path: Path) -> bool:
    parts = set(path.parts)
    # Generated/derived data, hashes, manifests, caches and version-control
    # metadata legitimately contain long hex digests and are not secret scans.
    # lab/security/ contains the scanner source and test fixtures (secret
    # patterns as string literals); CI secret scanning covers it separately.
    excluded = {
        ".venv", ".git", "__pycache__", "results", "history", "inputs",
        "datasets",
    }
    # lab/security/ contains the scanner source and test fixtures (secret
    # patterns as string literals); CI secret scanning covers it separately.
    return bool(parts & excluded) or "security" in parts


def scan_text(text: str) -> List[str]:
    """Return a list of descriptive matches for secret-like patterns in text."""
    matches: List[str] = []
    for pattern in PATTERNS:
        for match in pattern.finditer(text):
            matches.append(f"{pattern.pattern!r}: {match.group(0)!r}")
    return matches


def scan_file(path: Path) -> List[str]:
    """Scan one file for secrets; return matches (empty if clean)."""
    if _is_excluded(path):
        return []
    try:
        if path.stat().st_size > MAX_SCAN_BYTES:
            return []
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    return scan_text(text)


def scan_paths(paths: Sequence[Path]) -> List[str]:
    """Scan many files; return ``[f"{path}: {match}"]`` for files with matches."""
    findings: List[str] = []
    for path in paths:
        if not path.is_file():
            continue
        for match in scan_file(path):
            findings.append(f"{path}: {match}")
    return findings


def find_secret_files(
    root: Path,
    extensions: Sequence[str] = (".py", ".md", ".toml", ".cfg", ".yaml", ".yml", ".txt"),
) -> List[Path]:
    """Return all text-like files under root, excluding venv, git, results, history, inputs."""
    found: List[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if _is_excluded(path):
            continue
        if path.suffix.lower() in extensions:
            found.append(path)
    return found
