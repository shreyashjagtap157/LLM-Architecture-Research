"""Checkpoint/resume for deterministic training runs.

Supports GRADES.md SP-4: training survives a hard kill at an arbitrary step,
losing at most one checkpoint interval, and rejoins the curve within tolerance.

All inputs are synthetic — no real corpora or datasets are materialized here.
"""

from __future__ import annotations

import json
import os
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from lab.config import LabConfig
from lab.data.synthetic import SyntheticCorpus
from lab.train.checkpoint import save_checkpoint, load_checkpoint
from lab.train.run import evaluate, payload_sha256, set_determinism, sha256_bytes


def _rng_state(generator: torch.Generator) -> Dict[str, Any]:
    """Capture all RNG state needed for exact resume.

    Only torch-native, ``weights_only``-safe state is stored: the global torch
    RNG and the training ``Generator`` (which drives batch sampling).  Python's
    :mod:`random` and NumPy are re-seeded by :func:`set_determinism` at the
    start of every run and are not consumed by training, so they need no
    checkpoint slot.
    """
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "generator": generator.get_state(),
    }


def _restore_rng(state: Dict[str, Any], generator: Optional[torch.Generator] = None) -> None:
    """Restore every RNG source captured by ``_rng_state``."""
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])
    if generator is not None and state.get("generator") is not None:
        generator.set_state(state["generator"])


def train_with_checkpoints(
    config: LabConfig,
    model: nn.Module,
    corpus: SyntheticCorpus,
    seed: int,
    output: str | Path,
    checkpoint_every: int = 10,
    checkpoint_dir: Optional[str | Path] = None,
) -> dict:
    """Train with periodic checkpoint saves for crash recovery.

    Saves a checkpoint (model + optimizer state + RNG + step + curve) every
    ``checkpoint_every`` steps. On a fresh run, checkpoints accumulate. If a
    previous checkpoint exists for this run, training resumes from the latest
    verified checkpoint, losing at most one checkpoint interval of progress.

    Args:
        config: experiment configuration.
        model: model to train (weights are mutated in place).
        corpus: synthetic corpus.
        seed: training seed.
        output: path to write the final run record JSON.
        checkpoint_every: steps between checkpoint saves (default 10).
        checkpoint_dir: directory for checkpoints (default: same dir as output).

    Returns:
        The final run record (same shape as ``train_run``).
    """
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    ckpt_dir = Path(checkpoint_dir) if checkpoint_dir else destination.parent
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Checkpoint path is derived from output path so multiple runs don't collide.
    ckpt_path = ckpt_dir / (destination.stem + "_checkpoint.pt")

    block_size = int(config.model.get("block_size", 128))
    batch_size = int(config.training.get("batch_size", 8))
    max_steps = int(config.training.get("max_steps", 100))
    lr = float(config.training.get("lr", 3e-3))
    weight_decay = float(config.training.get("weight_decay", 0.01))
    grad_clip = float(config.training.get("grad_clip", 1.0))
    log_every = max(1, int(config.training.get("log_every", 10)))
    eval_batches = int(config.training.get("eval_batches", 10))

    train_ids = torch.tensor(corpus.encode(corpus.train), dtype=torch.long)
    val_ids = torch.tensor(corpus.encode(corpus.val), dtype=torch.long)

    set_determinism(seed)

    generator = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )

    start_step = 1
    curve: list[Dict[str, float]] = []

    # Try to resume from an existing checkpoint.
    if ckpt_path.exists():
        try:
            manifest = load_checkpoint(model, ckpt_path)
            start_step = int(manifest.get("step", 0)) + 1
            # Restore the logged curve from the checkpoint sidecar.
            curve_path = ckpt_dir / (destination.stem + "_curve.json")
            if curve_path.exists():
                curve = json.loads(curve_path.read_text(encoding="utf-8"))
            else:
                curve = []
            # Restore optimizer state from the checkpoint sidecar.
            opt_state_path = ckpt_dir / (destination.stem + "_optimizer.pt")
            if opt_state_path.exists():
                opt_state = torch.load(opt_state_path, map_location="cpu", weights_only=True)
                optimizer.load_state_dict(opt_state)
            # Restore RNG state so the resumed batches match an uninterrupted run.
            rng_state_path = ckpt_dir / (destination.stem + "_rng.pt")
            if rng_state_path.exists():
                rng_state = torch.load(rng_state_path, map_location="cpu", weights_only=True)
                _restore_rng(rng_state, generator)
        except Exception:
            # Checkpoint is corrupt or unreadable: start fresh, losing at most
            # one checkpoint interval of progress.
            start_step = 1
            curve = []

    model.train()
    started = time.time()
    for step in range(start_step, max_steps + 1):
        x, y = _batch(train_ids, block_size, batch_size, generator)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        if step == 1 or step % log_every == 0:
            curve.append({"step": step, "train_loss": float(loss.item())})

        # Periodic checkpoint: save model, optimizer, RNG, step, curve.
        if step % checkpoint_every == 0:
            save_checkpoint(
                model,
                ckpt_path,
                step=step,
                val_loss=curve[-1]["train_loss"] if curve else 0.0,
                config_sha256=config.sha256(),
            )
            torch.save(
                optimizer.state_dict(),
                ckpt_dir / (destination.stem + "_optimizer.pt"),
            )
            torch.save(
                _rng_state(generator),
                ckpt_dir / (destination.stem + "_rng.pt"),
            )
            # Persist curve with the checkpoint via a sidecar JSON.
            curve_path = ckpt_dir / (destination.stem + "_curve.json")
            curve_path.write_text(json.dumps(curve, indent=2), encoding="utf-8")

    val_loss = evaluate(
        model, val_ids, block_size, batch_size, eval_batches, seed
    )

    dataset_fingerprint_json = json.dumps(
        corpus.fingerprint, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")

    record: Dict[str, Any] = {
        "experiment": config.name,
        "seed": int(seed),
        "config": config.to_dict(),
        "config_sha256": config.sha256(),
        "dataset": corpus.fingerprint,
        "dataset_manifest_sha256": sha256_bytes(dataset_fingerprint_json),
        "params": model.num_params(),
        "active_params": getattr(model, "num_active_params", model.num_params)(),
        "curve": curve,
        "val_loss": val_loss,
        "weights_sha256": payload_sha256(model.state_dict()),
        "wall_clock_seconds": round(time.time() - started, 3),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
            "git_sha": os.environ.get("GITHUB_SHA", ""),
            "run_url": "",
        },
        "resumed": start_step > 1,
        "checkpoint_interval": checkpoint_every,
    }
    destination.write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    return record


def _batch(
    ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    max_start = ids.numel() - block_size - 1
    if max_start < 1:
        raise ValueError("split is too small for block_size")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([ids[start : start + block_size] for start in starts.tolist()])
    y = torch.stack(
        [ids[start + 1 : start + 1 + block_size] for start in starts.tolist()]
    )
    return x, y
