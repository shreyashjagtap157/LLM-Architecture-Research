"""EN-6: no secrets in the repository or artifacts; scanning stays enabled.

Heuristic scan for key-shaped strings (AWS keys, generic tokens, private-key
headers, sk- prefixed secrets, GitHub tokens). Paired with CI secret scanning.
Generated artifacts under results/ and hash manifests are excluded because they
legitimately contain SHA-256 digests, not secrets.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from lab.security.secrets import find_secret_files, scan_file, scan_text


def test_scan_text_flags_aws_key():
    matches = scan_text("key = AKIAIOSFODNN7EXAMPLE")
    assert any("AKIA" in m for m in matches)


def test_scan_text_flags_private_key():
    matches = scan_text("-----BEGIN RSA PRIVATE KEY-----")
    assert any("PRIVATE KEY" in m for m in matches)


def test_scan_text_flags_sk_secret():
    matches = scan_text("token = sk-abcdefghijklmnopqrstuv")
    assert any("sk-" in m for m in matches)


def test_scan_text_clean_for_hashes_and_tokens():
    # SHA-256 digests, config fingerprints and ordinary tokens are not secrets.
    clean = (
        "config_sha256: 1140947475a21cffda3a850ec9804d48c3a44ae2ff2397b2e9e2794d940a9370\n"
        "weights_sha256: 3aee8e3e1067a58f9b5cf039b99f4aa40c4c0ac4bdc250a48166a3b54787e75a\n"
        "val_loss: 0.3699475005\n"
        "token: hello_world_42\n"
    )
    assert scan_text(clean) == []


def test_scan_file_flags_secret(tmp_path):
    secret_file = tmp_path / "secrets.toml"
    secret_file.write_text('api_key = "sk-abcdefghijklmnopqrstuvwxyz"\n', encoding="utf-8")
    matches = scan_file(secret_file)
    assert matches


def test_scan_file_clean_for_plain_text(tmp_path):
    clean = tmp_path / "readme.md"
    clean.write_text("# Hello\nThis is just documentation with no secrets.\n", encoding="utf-8")
    assert scan_file(clean) == []


def test_scan_repo_finds_no_secrets():
    """The committed repository must contain no key-shaped strings."""
    root = Path(__file__).resolve().parents[3]  # repo root
    findings = []
    for path in find_secret_files(root):
        for match in scan_file(path):
            findings.append(f"{path}: {match}")
    assert findings == [], f"secrets found in committed files:\n" + "\n".join(findings)
