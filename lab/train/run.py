"""Deterministic training loop and run record for synthetic corpora.

Trains a lab model on a SyntheticCorpus with every source of randomness pinned,
emits an immutable run record (config hash, data fingerprint, per-step loss
curve, validation loss, weights SHA-256, environment) and writes it to disk.

Two runs with the same LabConfig, seed and machine must reproduce within
tolerance; a different seed must move the curve.  That contract is verified by
lab/train/verify.py using the same clause as Gate 1.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import random
import sys
import time

import gc
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn

from lab.config import LabConfig
from lab.data.synthetic import SyntheticCorpus
from lab.telemetry import Telemetry, record_event, timed


class TrainingPaused(RuntimeError):
    """Raised when a pause sentinel is seen; a checkpoint has already been written."""


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def set_determinism(seed: int) -> None:
    """Pin every source of randomness the trainer can reach."""
    os.environ.setdefault("PYTHONHASHSEED", "0")
    # Without this cuBLAS prints a UserWarning on every CUDA matmul, which
    # floods the log and slows training. Must be set before CUDA is initialised;
    # entrypoints also set it before importing torch.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        # Respect an explicit CPU budget (LAB_TORCH_THREADS); default 1 for
        # determinism. Never uncapped.
        torch.set_num_threads(max(1, int(os.environ.get("LAB_TORCH_THREADS", "1"))))
    except (RuntimeError, ValueError):
        pass


def get_device() -> torch.device:
    """Return CUDA device if available, else CPU.

    LAB_FORCE_CPU=1 overrides the GPU preference for battery operation
    (the user-specified rule: CPU on battery, GPU when charging).
    """
    if os.environ.get("LAB_FORCE_CPU") == "1":
        return torch.device("cpu")
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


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


@torch.no_grad()
def evaluate(
    model: nn.Module,
    ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    batches: int,
    seed: int,
    telemetry: Optional[Telemetry] = None,
) -> float:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0

    record_event(
        telemetry,
        "lab.train.eval.start",
        fields={"batches": batches, "block_size": block_size, "batch_size": batch_size},
    )

    with timed(telemetry, "lab.train.eval"):
        device = next(model.parameters()).device
        for _ in range(batches):
            x, y = _batch(ids, block_size, batch_size, generator)
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            total += float(loss.item())
    model.train()
    mean_loss = total / batches

    record_event(
        telemetry,
        "lab.train.eval.end",
        fields={"val_loss": mean_loss, "batches": batches},
    )
    return mean_loss


def payload_sha256(state: Dict[str, torch.Tensor]) -> str:
    """Hash weights so two runs can be compared without shipping checkpoints."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL")
    repo = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    if server and repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return ""


def train_run(
    config: LabConfig,
    model: nn.Module,
    corpus: SyntheticCorpus,
    seed: int,
    output: str | Path,
    text_path: Optional[str] = None,
    telemetry: Optional[Telemetry] = None,
) -> dict:
    """Train one deterministic run and write its record to ``output``."""
    started = time.time()

    record_event(
        telemetry,
        "lab.train.run.start",
        fields={
            "experiment": config.name,
            "seed": seed,
            "config_sha256": config.sha256(),
            "block_size": int(config.model.get("block_size", 128)),
            "device": str(get_device()),
        },
    )

    try:
        set_determinism(seed)

        block_size = int(config.model.get("block_size", 128))
        batch_size = int(config.training.get("batch_size", 8))
        max_steps = int(config.training.get("max_steps", 100))
        lr = float(config.training.get("lr", 3e-3))
        weight_decay = float(config.training.get("weight_decay", 0.01))
        grad_clip = float(config.training.get("grad_clip", 1.0))
        log_every = max(1, int(config.training.get("log_every", 10)))
        eval_batches = int(config.training.get("eval_batches", 10))

        # --- device: GPU-first, and GPU-only when required ------------------
        require_gpu = bool(config.training.get("require_gpu", False)) or (
            os.environ.get("LAB_REQUIRE_GPU") == "1"
        )
        if require_gpu and not torch.cuda.is_available():
            raise RuntimeError(
                "GPU training required (require_gpu / LAB_REQUIRE_GPU=1) but CUDA "
                "is not available; refusing to fall back to CPU"
            )
        device = get_device()
        model = model.to(device)
        if device.type == "cuda":
            off_device = [n for n, p in model.named_parameters() if not p.is_cuda]
            if off_device:
                raise RuntimeError(f"parameters left on CPU while training on CUDA: {off_device}")

        with timed(telemetry, "lab.train.data.load"):
            # Keep the token streams on the host and copy one batch per step:
            # building batches on the GPU with a Python loop launches dozens of
            # tiny kernels and forces a host sync every step.
            train_ids = torch.tensor(corpus.encode(corpus.train), dtype=torch.long)
            val_ids = torch.tensor(corpus.encode(corpus.val), dtype=torch.long)

        generator = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=lr, weight_decay=weight_decay
        )
        curve: list[Dict[str, float]] = []
        model.train()

        # --- checkpoint / pause / resume ------------------------------------
        checkpoint_every = int(config.training.get("checkpoint_every", 0) or 0)
        ckpt_path = Path(config.training.get("checkpoint_path") or output.with_suffix(".ckpt"))
        pause_file = Path(config.training.get("pause_file") or f"{ckpt_path}.pause")

        def save_checkpoint(step: int) -> None:
            ckpt_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
            torch.save(
                {
                    "step": step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "generator_state": generator.get_state(),
                    "curve": curve,
                    "seed": int(seed),
                    "config_sha256": config.sha256(),
                },
                tmp_path,
            )
            tmp_path.replace(ckpt_path)
            record_event(
                telemetry,
                "lab.train.checkpoint",
                fields={"step": step, "path": str(ckpt_path)},
            )

        start_step = 0
        resume_from = config.training.get("resume_from")
        if resume_from:
            resume_path = Path(resume_from)
            if not resume_path.exists():
                raise FileNotFoundError(f"resume checkpoint not found: {resume_path}")
            # Load on CPU: the generator state must be a CPU ByteTensor, and
            # load_state_dict casts weights/optimizer state to the model device.
            state = torch.load(resume_path, map_location="cpu", weights_only=False)
            if int(state.get("seed", seed)) != int(seed):
                raise ValueError(
                    f"checkpoint seed {state.get('seed')} != run seed {seed}"
                )
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            generator.set_state(state["generator_state"])
            curve = list(state.get("curve", []))
            start_step = int(state["step"])
            # Free the CPU-resident checkpoint copies now that weights live on
            # the GPU; otherwise the checkpoint doubles host RAM for the run.
            del state
            gc.collect()
            record_event(
                telemetry,
                "lab.train.resume",
                fields={"step": start_step, "path": str(resume_path)},
            )

        model.train()

        for step in range(start_step + 1, max_steps + 1):
            x, y = _batch(train_ids, block_size, batch_size, generator)
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            _, loss = model(x, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()

            grad_norm_before = torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            optimizer.step()

            if step == 1 or step % log_every == 0:
                curve.append({"step": step, "train_loss": float(loss.item())})
                record_event(
                    telemetry,
                    "lab.train.step",
                    fields={
                        "step": step,
                        "train_loss": float(loss.item()),
                        "grad_norm_before": float(grad_norm_before),
                        "grad_clip": grad_clip,
                    },
                )

            if checkpoint_every and step % checkpoint_every == 0:
                save_checkpoint(step)
                if pause_file.exists():
                    # Pause at a checkpoint boundary so the save is consistent.
                    pause_file.unlink()
                    raise TrainingPaused(
                        f"paused at step {step}/{max_steps}; "
                        f"resume from {ckpt_path}"
                    )

        if checkpoint_every:
            save_checkpoint(max_steps)

        val_loss = evaluate(
            model, val_ids, block_size, batch_size, eval_batches, seed
        )

        record_event(
            telemetry,
            "lab.train.eval",
            fields={"val_loss": val_loss, "eval_batches": eval_batches},
        )

        record: Dict[str, Any] = {
            "experiment": config.name,
            "seed": int(seed),
            "config": config.to_dict(),
            "config_sha256": config.sha256(),
            "dataset": corpus.fingerprint,
            "dataset_manifest_sha256": sha256_bytes(
                json.dumps(corpus.fingerprint, sort_keys=True, separators=(",", ":")).encode(
                    "utf-8"
                )
            ),
            "params": model.num_params(),
            "active_params": getattr(model, "num_active_params", model.num_params)(),
            "curve": curve,
            "val_loss": val_loss,
            "resumed_from_step": start_step,
            "checkpoint_path": str(ckpt_path) if checkpoint_every else None,
            "weights_sha256": payload_sha256(model.state_dict()),
            "wall_clock_seconds": round(time.time() - started, 3),
            "environment": {
                "python": sys.version.split()[0],
                "torch": torch.__version__,
                "numpy": np.__version__,
                "platform": platform.platform(),
                "threads": torch.get_num_threads(),
                "git_sha": os.environ.get("GITHUB_SHA", ""),
                "run_url": run_url(),
                "device": str(device),
                "cuda_available": torch.cuda.is_available(),
                "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                "cuda_memory_total_mb": round(torch.cuda.get_device_properties(0).total_memory / 1024**2, 2) if torch.cuda.is_available() else None,
                "cuda_memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024**2, 2) if torch.cuda.is_available() else None,
                "cuda_memory_peak_mb": round(torch.cuda.max_memory_allocated(0) / 1024**2, 2) if torch.cuda.is_available() else None,
                "dependencies": config.dependencies,
            },
        }
    except TrainingPaused:
        raise
    except Exception as exc:  # noqa: BLE001 — emit failure event, then re-raise
        record_event(
            telemetry,
            "lab.train.run.failure",
            fields={"experiment": config.name, "seed": seed},
            error=exc,
            error_code="ERR_TRAIN_FAILED",
        )
        raise

    record_event(
        telemetry,
        "lab.train.run.end",
        fields={
            "experiment": config.name,
            "seed": seed,
            "val_loss": record["val_loss"],
            "wall_clock_seconds": record["wall_clock_seconds"],
        },
    )
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(record, indent=2, sort_keys=True), encoding="utf-8"
    )
    return record
