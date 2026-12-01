"""Deterministic training loop and the run record it emits."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import data as data_mod
from .config import ExperimentConfig
from .model import TinyGPT


def set_determinism(seed: int) -> None:
    """Pin every source of randomness the harness can reach.

    Cross-machine bitwise equality is not promised; same machine, same seed and
    same config is the contract Gate 1 tests.
    """
    os.environ.setdefault("PYTHONHASHSEED", "0")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        torch.set_num_threads(1)
    except RuntimeError:
        pass


def run_url() -> str:
    server = os.environ.get("GITHUB_SERVER_URL")
    repo = os.environ.get("GITHUB_REPOSITORY")
    run_id = os.environ.get("GITHUB_RUN_ID")
    if server and repo and run_id:
        return f"{server}/{repo}/actions/runs/{run_id}"
    return ""


def _batch(ids: torch.Tensor, block_size: int, batch_size: int, generator: torch.Generator):
    max_start = ids.numel() - block_size - 1
    if max_start < 1:
        raise ValueError("split is too small for block_size")
    starts = torch.randint(0, max_start, (batch_size,), generator=generator)
    x = torch.stack([ids[start:start + block_size] for start in starts.tolist()])
    y = torch.stack([ids[start + 1:start + 1 + block_size] for start in starts.tolist()])
    return x, y


@torch.no_grad()
def evaluate(
    model: TinyGPT,
    ids: torch.Tensor,
    block_size: int,
    batch_size: int,
    batches: int,
    seed: int,
) -> float:
    model.eval()
    generator = torch.Generator().manual_seed(seed)
    total = 0.0
    for _ in range(batches):
        x, y = _batch(ids, block_size, batch_size, generator)
        _, loss = model(x, y)
        total += float(loss.item())
    model.train()
    return total / batches


def payload_sha256(state: dict) -> str:
    """Hash weights so two runs can be compared without shipping checkpoints."""
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def train_run(
    config: ExperimentConfig,
    seed: int,
    output: str | Path,
    text_path: str | None = None,
) -> dict:
    started = time.time()
    set_determinism(seed)
    path = text_path or config.text_path
    corpus = data_mod.load_corpus(path, config.val_fraction, config.test_fraction)
    fp = data_mod.fingerprint(corpus, path)
    train_ids = torch.tensor(corpus.encode(corpus.train), dtype=torch.long)
    val_ids = torch.tensor(corpus.encode(corpus.val), dtype=torch.long)

    model = TinyGPT(
        vocab_size=corpus.vocab_size,
        block_size=config.block_size,
        n_layer=config.n_layer,
        n_head=config.n_head,
        d_model=config.d_model,
        dropout=config.dropout,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    generator = torch.Generator().manual_seed(seed)
    curve = []
    model.train()
    for step in range(1, config.max_steps + 1):
        x, y = _batch(train_ids, config.block_size, config.batch_size, generator)
        _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip)
        optimizer.step()
        if step == 1 or step % config.log_every == 0:
            curve.append({"step": step, "train_loss": float(loss.item())})

    val_loss = evaluate(
        model, val_ids, config.block_size, config.batch_size, config.eval_batches, seed
    )
    record = {
        "experiment": config.name,
        "seed": seed,
        "config": config.to_dict(),
        "config_sha256": config.sha256(),
        "dataset": fp,
        "dataset_manifest_sha256": data_mod.fingerprint_sha256(fp),
        "params": model.num_params(),
        "curve": curve,
        "val_loss": val_loss,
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
        },
    }
    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return record
