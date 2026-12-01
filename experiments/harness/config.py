"""Experiment configuration: one frozen dataclass, one canonical hash."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path


@dataclasses.dataclass(frozen=True)
class ExperimentConfig:
    """Every input that can change a number belongs here and nowhere else."""

    name: str = "gate1-baseline-char-transformer"
    text_path: str = "experiments/v9_character_pilot/tinyshakespeare_30k.txt"
    block_size: int = 128
    n_layer: int = 3
    n_head: int = 4
    d_model: int = 192
    dropout: float = 0.0
    batch_size: int = 8
    max_steps: int = 120
    log_every: int = 10
    eval_batches: int = 10
    lr: float = 3e-3
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    val_fraction: float = 0.1
    test_fraction: float = 0.1

    def __post_init__(self) -> None:
        if self.d_model % self.n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if not 0.0 <= self.val_fraction < 1.0 or not 0.0 <= self.test_fraction < 1.0:
            raise ValueError("split fractions must be in [0, 1)")
        if self.val_fraction + self.test_fraction >= 1.0:
            raise ValueError("val and test fractions must leave a training split")
        for field in ("block_size", "batch_size", "max_steps", "log_every", "eval_batches"):
            if getattr(self, field) < 1:
                raise ValueError(f"{field} must be positive")

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def canonical_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))

    def sha256(self) -> str:
        return hashlib.sha256(self.canonical_json().encode("utf-8")).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "ExperimentConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("config file must contain a JSON object")
        known = {field.name for field in dataclasses.fields(cls)}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {unknown}")
        return cls(**raw)
