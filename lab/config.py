"""Versioned, hashed, frozen experiment configuration.

Every input that can change a number belongs here and nowhere else.  Configs are
frozen dataclasses with a canonical JSON serialization and a SHA-256 fingerprint
so that two runs using the same config (and seed) are provably using the same
inputs, and so that a config change is detectable without shipping code.

The module is intentionally dependency-free outside the standard library so that
config loading, hashing and comparison never require a machine-learning stack.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

# All configuration keys are frozen at module import time.  Unknown keys are
# rejected on load so that typos or stale keys cannot silently alter an
# experiment.
_CONFIG_VERSION = "1.0"
_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def canonical_json(payload: Any) -> str:
    """Stable, canonical JSON for a JSON-serializable value."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclasses.dataclass(frozen=True)
class LabConfig:
    """A frozen, versioned experiment configuration.

    Attributes:
        version: Configuration schema version (always set to ``_CONFIG_VERSION``
            on construction; supplied values are validated against it).
        name: Human-readable experiment name.
        seed: Master RNG seed; derived per-stage seeds are computed from this.
        model: Dictionary describing the model architecture (family, sizes,
            operator choices). Contents are architecture-specific but must be
            JSON-serializable primitives.
        training: Dictionary describing the training recipe (steps, batch size,
            optimizer, learning rate, precision).
        data: Dictionary describing the data recipe (synthetic corpus kind,
            length, vocab, split fractions). Real-corpus entries are recorded
            only by manifest hash; bytes are never stored here.
        eval: Dictionary describing evaluation targets and thresholds.
        resources: Resource bounds (max steps, max wall-clock seconds, device).
        tags: Free-form string tags for filtering the experiment registry.
        dependencies: Pinned dependency versions (package -> version) used by
            this run; recorded in the run record environment for supply-chain
            traceability. Defaults to an empty mapping.
    """

    version: str = _CONFIG_VERSION
    name: str = "lab-experiment"
    seed: int = 0
    model: Dict[str, Any] = dataclasses.field(default_factory=dict)
    training: Dict[str, Any] = dataclasses.field(default_factory=dict)
    data: Dict[str, Any] = dataclasses.field(default_factory=dict)
    eval: Dict[str, Any] = dataclasses.field(default_factory=dict)
    resources: Dict[str, Any] = dataclasses.field(default_factory=dict)
    tags: List[str] = dataclasses.field(default_factory=list)
    dependencies: Dict[str, str] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.version != _CONFIG_VERSION:
            raise ValueError(f"unsupported config version: {self.version!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("name must be a non-empty string")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        for field_name in ("model", "training", "data", "eval", "resources"):
            value = getattr(self, field_name)
            if not isinstance(value, dict):
                raise ValueError(f"{field_name} must be a mapping")
        if not isinstance(self.tags, list) or not all(isinstance(t, str) for t in self.tags):
            raise ValueError("tags must be a list of strings")
        object.__setattr__(self, "tags", list(self.tags))
        if not isinstance(self.dependencies, dict) or not all(
            isinstance(k, str) and isinstance(v, str) for k, v in self.dependencies.items()
        ):
            raise ValueError("dependencies must be a mapping of string to string")

    # -- serialization -------------------------------------------------

    def to_dict(self) -> Dict[str, Any]:
        return dataclasses.asdict(self)

    def canonical_json(self) -> str:
        return canonical_json(self.to_dict())

    def sha256(self) -> str:
        return sha256_text(self.canonical_json())

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "LabConfig":
        if not isinstance(raw, dict):
            raise ValueError("config must be a JSON object")
        known = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        # Validate nested dicts are really dicts (JSON always gives dicts, but
        # be defensive for programmatic construction).
        for field_name in ("model", "training", "data", "eval", "resources"):
            value = raw.get(field_name, {})
            if value is not None and not isinstance(value, dict):
                raise ValueError(f"{field_name} must be a mapping if present")
        tags = raw.get("tags", [])
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ValueError("tags must be a list of strings")
        return cls(**raw)

    @classmethod
    def load(cls, path: str | Path) -> "LabConfig":
        text = Path(path).read_text(encoding="utf-8")
        raw = json.loads(text)
        return cls.from_dict(raw)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.canonical_json() + "\n", encoding="utf-8")


def config_fingerprint(config: LabConfig) -> Dict[str, str]:
    """Return both the config hash and its canonical JSON for provenance records."""
    return {"config_sha256": config.sha256(), "config_json": config.canonical_json()}
