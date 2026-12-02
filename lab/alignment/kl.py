"""KL-regularized reward training on synthetic pairs.

Trains a policy to maximize a scalar reward while staying close (in KL) to a
reference model. The reward here is a deterministic synthetic scoring function
over the response text (e.g. length + keyword presence) — a proxy for a learned
reward model, kept fully local and offline.

Loss per sequence: -(reward(response)) + beta * KL(policy || reference),
estimated over response token log-probs.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.alignment.data import AlignmentPair, encode_response_only


def _default_reward(response: str) -> float:
    """Synthetic scalar reward: rewards longer, vowel-rich responses."""
    if not response:
        return 0.0
    vowels = sum(1 for ch in response if ch.lower() in "aeiou")
    return 0.5 * len(response) + 0.1 * vowels


def kl_regularized_train_step(
    model: nn.Module,
    reference: nn.Module,
    optimizer: torch.optim.Optimizer,
    pairs: List[AlignmentPair],
    corpus,
    *,
    block_size: int,
    batch_size: int,
    seed: int,
    beta: float = 0.1,
    reward_fn: Callable[[str], float] = _default_reward,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """One KL-regularized reward training step.

    Maximizes reward(response) while keeping the policy close to the reference
    via KL divergence on response log-probs.

    Returns dict with loss, mean reward, mean KL.
    """
    stoi = corpus.stoi
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randint(0, len(pairs), (batch_size,), generator=rng)

    inputs: List[List[int]] = []
    labels: List[List[int]] = []
    rewards: List[float] = []

    for idx in indices.tolist():
        pair = pairs[idx]
        prompt_ids, response_ids = pair.to_ids(stoi)
        ii, lb = encode_response_only(prompt_ids, response_ids, block_size)
        inputs.append(ii)
        labels.append(lb)
        rewards.append(reward_fn(pair.response))

    input_ids = torch.tensor(inputs, dtype=torch.long)
    labels_t = torch.tensor(labels, dtype=torch.long)
    rewards_t = torch.tensor(rewards, dtype=torch.float32)

    model.train()
    reference.eval()
    optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        ref_log_probs = _response_log_probs(reference, input_ids, labels_t)

    policy_log_probs = _response_log_probs(model, input_ids, labels_t)

    # KL(policy || reference) per sequence = mean over response positions of
    # (policy_log_prob - ref_log_prob).
    kl_per_seq = policy_log_probs - ref_log_probs

    # Objective: maximize reward - beta * KL  =>  minimize -(reward - beta*KL)
    # Scale reward to [batch] and KL to [batch].
    objective = rewards_t - beta * kl_per_seq
    loss = -objective.mean()

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    return {
        "loss": float(loss.item()),
        "mean_reward": float(rewards_t.mean().item()),
        "mean_kl": float(kl_per_seq.mean().item()),
    }


def _response_log_probs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    logits, _ = model(input_ids, labels)
    log_probs = F.log_softmax(logits, dim=-1)
    gathered = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    mask = (labels != -100).float()
    gathered = gathered * mask
    response_lengths = mask.sum(dim=-1).clamp(min=1.0)
    return gathered.sum(dim=-1) / response_lengths


def kl_regularized_train_run(
    model: nn.Module,
    corpus,
    *,
    block_size: int,
    batch_size: int,
    max_steps: int,
    lr: float = 3e-3,
    beta: float = 0.1,
    seed: int = 0,
    grad_clip: float = 1.0,
    log_every: int = 10,
) -> Dict[str, Any]:
    """Run deterministic KL-regularized reward training for max_steps."""
    started = time.time()
    torch.manual_seed(seed)
    np.random.seed(seed)

    reference = copy.deepcopy(model)
    for param in reference.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    curve: List[Dict[str, float]] = []
    model.train()
    for step in range(1, max_steps + 1):
        record = kl_regularized_train_step(
            model,
            reference,
            optimizer,
            list(corpus.sft_pairs),
            corpus,
            block_size=block_size,
            batch_size=batch_size,
            seed=seed + step,
            beta=beta,
            grad_clip=grad_clip,
        )
        if step == 1 or step % log_every == 0:
            curve.append({"step": step, "train_loss": record["loss"]})

    weights_sha256 = _payload_sha256(model.state_dict())

    return {
        "experiment": "kl_reward",
        "seed": int(seed),
        "block_size": int(block_size),
        "batch_size": int(batch_size),
        "max_steps": int(max_steps),
        "lr": float(lr),
        "beta": float(beta),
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


def sha256_text(text: str) -> str:
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


def _payload_sha256(state: Dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        digest.update(key.encode("utf-8"))
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()
