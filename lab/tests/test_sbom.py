"""SBOM generation tests: synthetic, CPU-local, deterministic.

No network, no downloads, no real corpora.  Verifies that the SBOM generator
produces well-formed entries from installed packages and that the lockfile
drift checker catches inconsistencies.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from lab.licence_allowlist import check_licence_allowlist
from lab.sbom import check_lockfile_drift, generate_sbom, main, sbom_to_dict, write_sbom


def test_generate_sbom_returns_entries_with_name_version_licence():
    sbom = generate_sbom()
    assert len(sbom) > 0
    for entry in sbom:
        assert set(entry) == {"name", "version", "licence"}
        assert entry["name"]
        assert entry["version"]


def test_generate_sbom_is_sorted_by_name():
    sbom = generate_sbom()
    names = [entry["name"].lower() for entry in sbom]
    assert names == sorted(names)


def test_generate_sbom_includes_core_packages():
    sbom = generate_sbom()
    by_name = sbom_to_dict(sbom)
    assert "numpy" in by_name
    assert "torch" in by_name
    assert "pytest" in by_name


def test_write_sbom_round_trip(tmp_path):
    path = tmp_path / "sbom.json"
    write_sbom(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, list)
    assert len(data) > 0
    assert set(data[0]) == {"licence", "name", "version"}


def test_check_lockfile_drift_no_drift():
    drifts = check_lockfile_drift(
        "requirements.txt", "requirements.lock.txt"
    )
    assert drifts == [], f"unexpected lockfile drift: {drifts}"


def test_check_lockfile_drift_detects_missing_package(tmp_path):
    req = tmp_path / "requirements.txt"
    lock = tmp_path / "requirements.lock.txt"
    req.write_text("torch==2.15.0+cpu\nnumpy==2.5.5\n", encoding="utf-8")
    lock.write_text("numpy==2.5.5\n", encoding="utf-8")
    drifts = check_lockfile_drift(req, lock)
    assert any("torch" in d and "missing" in d for d in drifts)


def test_check_lockfile_drift_detects_version_mismatch(tmp_path):
    req = tmp_path / "requirements.txt"
    lock = tmp_path / "requirements.lock.txt"
    req.write_text("torch==2.15.0+cpu\n", encoding="utf-8")
    lock.write_text("torch==2.10.0+cpu\n", encoding="utf-8")
    drifts = check_lockfile_drift(req, lock)
    assert any("2.15.0+cpu" in d and "2.10.0+cpu" in d for d in drifts)


def test_main_checks_pass(capsys):
    """main() with no arguments runs all checks and reports success."""
    main([])
    captured = capsys.readouterr()
    assert "ML-4 supply-chain checks passed" in captured.out


def test_main_exits_nonzero_on_licence_violation(monkeypatch, capsys):
    """main() exits non-zero when a licence allowlist violation exists."""
    import lab.sbom as sbom_module

    monkeypatch.setattr(
        sbom_module,
        "check_licence_allowlist",
        lambda sbom: [
            {"name": "bad-pkg", "version": "1.0", "licence": "GPL-3.0-only"}
        ],
    )
    monkeypatch.setattr(sbom_module, "check_lockfile_drift", lambda **kw: [])
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "LICENCE VIOLATION" in captured.out


def test_main_exits_nonzero_on_lockfile_drift(monkeypatch, capsys):
    """main() exits non-zero when lockfile drift is detected."""
    import lab.sbom as sbom_module

    monkeypatch.setattr(sbom_module, "check_licence_allowlist", lambda sbom: [])
    monkeypatch.setattr(
        sbom_module,
        "check_lockfile_drift",
        lambda **kw: ["numpy: requirements.txt=2.5.5, requirements.lock.txt=2.4.0"],
    )
    with pytest.raises(SystemExit) as excinfo:
        main([])
    assert excinfo.value.code == 1
    captured = capsys.readouterr()
    assert "LOCKFILE DRIFT" in captured.out
