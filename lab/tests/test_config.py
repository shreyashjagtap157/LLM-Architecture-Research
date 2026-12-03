"""Property tests for lab/config.py: version pinning, canonical hashing,
schema validation and serialization round-trips."""

from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import pytest

from lab.config import LabConfig, canonical_json, config_fingerprint, sha256_text


def test_config_is_frozen():
    config = LabConfig(name="x", seed=1)
    with pytest.raises(dataclasses.FrozenInstanceError):
        config.seed = 2  # type: ignore[misc]


def test_config_version_is_pinned():
    config = LabConfig()
    assert config.version == "1.0"
    with pytest.raises(ValueError):
        LabConfig(version="0.9")


def test_config_hash_is_canonical_and_stable():
    first = LabConfig(name="exp-a", seed=7, model={"d_model": 128})
    second = LabConfig.from_dict(json.loads(first.canonical_json()))
    assert first.sha256() == second.sha256()
    assert len(first.sha256()) == 64
    assert first.sha256() != LabConfig(name="exp-a", seed=8).sha256()
    assert first.sha256() != LabConfig(name="exp-a", seed=7, model={"d_model": 256}).sha256()


def test_config_rejects_unknown_keys(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({"name": "x", "bogus_key": 1}), encoding="utf-8")
    with pytest.raises(ValueError):
        LabConfig.load(path)


def test_config_save_and_load_round_trip(tmp_path):
    config = LabConfig(
        name="round-trip",
        seed=42,
        model={"family": "dense", "d_model": 256, "n_layer": 4},
        training={"steps": 1000, "lr": 3e-4},
        data={"kind": "markov", "length": 5000},
        tags=["pilot", "determinism"],
    )
    path = tmp_path / "config.json"
    config.save(path)
    loaded = LabConfig.load(path)
    assert loaded == config
    assert loaded.sha256() == config.sha256()


def test_canonical_json_is_stable():
    payload = {"b": 2, "a": 1, "c": {"d": 4, "e": 3}}
    assert canonical_json(payload) == canonical_json(payload)
    assert canonical_json(payload) != canonical_json({"b": 2, "a": 1})


def test_config_fingerprint_returns_hash_and_json():
    config = LabConfig(name="fp", seed=3)
    fp = config_fingerprint(config)
    assert set(fp) == {"config_sha256", "config_json"}
    assert fp["config_sha256"] == config.sha256()
    assert len(fp["config_sha256"]) == 64


def test_config_rejects_negative_seed():
    with pytest.raises(ValueError):
        LabConfig(seed=-1)


def test_config_rejects_non_string_tags():
    with pytest.raises(ValueError):
        LabConfig(tags=["ok", 1])  # type: ignore[list-item]


def test_config_dependencies_default_empty():
    config = LabConfig(name="x", seed=1)
    assert config.dependencies == {}


def test_config_dependencies_round_trip(tmp_path):
    config = LabConfig(
        name="deps",
        seed=1,
        dependencies={"torch": "2.15.0+cpu", "numpy": "2.5.5"},
    )
    path = tmp_path / "config.json"
    config.save(path)
    loaded = LabConfig.load(path)
    assert loaded.dependencies == {"torch": "2.15.0+cpu", "numpy": "2.5.5"}
    assert loaded.sha256() == config.sha256()


def test_config_dependencies_changes_hash():
    base = LabConfig(name="x", seed=1)
    with_deps = LabConfig(name="x", seed=1, dependencies={"torch": "2.15.0+cpu"})
    assert base.sha256() != with_deps.sha256()


def test_config_rejects_non_string_dependency_keys():
    with pytest.raises(ValueError):
        LabConfig(dependencies={1: "2.0"})  # type: ignore[dict-item]


def test_config_rejects_non_string_dependency_values():
    with pytest.raises(ValueError):
        LabConfig(dependencies={"torch": 2.0})  # type: ignore[dict-item]


def test_lockfile_matches_requirements_txt():
    """Every pinned package in requirements.txt must appear in requirements.lock.txt
    with the same version, so the lockfile is a superset of the root manifest."""
    import re
    from pathlib import Path

    def pinned(path: Path) -> dict[str, str]:
        result = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            match = re.match(r"^([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+\-]+)$", line)
            if match:
                result[match.group(1).lower()] = match.group(2)
        return result

    root = pinned(Path("requirements.txt"))
    lock = pinned(Path("requirements.lock.txt"))
    for name, version in root.items():
        assert name in lock, f"{name} missing from requirements.lock.txt"
        assert lock[name] == version, (
            f"{name} version mismatch: requirements.txt={version}, "
            f"requirements.lock.txt={lock[name]}"
        )
