"""Supervised fine-tuning (SFT) on synthetic instruction/response pairs.

Trains a decoder model to predict response tokens given a prompt, computing
cross-entropy loss only on response positions (prompt positions masked with -100).
Deterministic: same model, data, seed -> same result. CPU-only, no downloads.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.alignment.data import AlignmentPair, AlignmentCorpus, encode_response_only, sha256_text


def sft_train_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    pairs: List[AlignmentPair],
    corpus: AlignmentCorpus,
    *,
    block_size: int,
    batch_size: int,
    seed: int,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """One SFT training step over a random batch of (prompt, response) pairs.

    Args:
        model: decoder model with forward(idx, targets) -> (logits, loss).
        optimizer: optimizer stepped once.
        pairs: SFT pairs to sample from.
        corpus: alignment corpus (provides stoi vocab mapping).
        block_size: max sequence length.
        batch_size: number of pairs per step.
        seed: RNG seed for batch sampling.
        grad_clip: max gradient norm.

    Returns:
        Dict with ``loss`` (mean cross-entropy over response tokens) and
        ``n_response_tokens`` (number of non-ignored label positions).
    """
    stoi = corpus.stoi
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randint(0, len(pairs), (batch_size,), generator=rng)

    input_ids_list: List[List[int]] = []
    labels_list: List[List[int]] = []
    for idx in indices.tolist():
        pair = pairs[idx]
        prompt_ids, response_ids = pair.to_ids(stoi)
        input_ids, labels = encode_response_only(prompt_ids, response_ids, block_size)
        input_ids_list.append(input_ids)
        labels_list.append(labels)

    input_ids = torch.tensor(input_ids_list, dtype=torch.long)
    labels = torch.tensor(labels_list, dtype=torch.long)

    model.train()
    optimizer.zero_grad(set_to_none=True)
    _, loss = model(input_ids, labels)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    n_response_tokens = int((labels != -100).sum().item())
    return {
        "loss": float(loss.item()),
        "n_response_tokens": n_response_tokens,
    }


def sft_train_run(
    model: nn.Module,
    corpus: AlignmentCorpus,
    *,
    block_size: int,
    batch_size: int,
    max_steps: int,
    lr: float = 3e-3,
    seed: int = 0,
    grad_clip: float = 1.0,
    log_every: int = 10,
) -> Dict[str, Any]:
    """Run deterministic SFT for max_steps and return a run record.

    Mirrors lab/train/run.train_run in structure (config hash, curve,
    weights_sha256, environment) so SFT records can be fingerprinted and
    registered the same way as pretraining runs.
    """
    started = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    curve: List[Dict[str, float]] = []
    model.train()
    for step in range(1, max_steps + 1):
        record = sft_train_step(
            model,
            optimizer,
            list(corpus.sft_pairs),
            corpus,
            block_size=block_size,
            batch_size=batch_size,
            seed=seed + step,
            grad_clip=grad_clip,
        )
        if step == 1 or step % log_every == 0:
            curve.append({"step": step, "train_loss": record["loss"]})

    weights_sha256 = _payload_sha256(model.state_dict())

    return {
        "experiment": "sft",
        "seed": int(seed),
        "block_size": int(block_size),
        "batch_size": int(batch_size),
        "max_steps": int(max_steps),
        "lr": float(lr),
        "dataset": corpus.fingerprint,
        "dataset_manifest_sha256": sha256_text(
            json.dumps(corpus.fingerprint, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ),
        "params": model.num_params(),
        "curve": curve,
        "final_train_loss": curve[-1]["train_loss"] if curve else 0.0,
        "weights_sha256": weights_sha256,
        "wall_clock_seconds": round(time.time() - started, 3),
        "environment": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "numpy": np.__version__,
            "platform": platform.platform(),
            "threads": torch.get_num_threads(),
        },
    }


def _payload_sha256(state: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
