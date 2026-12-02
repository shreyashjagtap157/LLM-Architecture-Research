"""Direct Preference Optimization (DPO) on synthetic preference triples.

Implements the DPO loss (Rafailov et al. 2023) as a reward-model-free
alignment method:

    L_DPO = -E[ log sigmoid( beta * (logp_ref(chosen|x) - logp_rejected|x)
                              - (logp_pi(chosen|x) - logp_pi(rejected|x)) ) ]

where logp is the token-level log-probability of the response conditioned on the
prompt, computed only over response positions. The reference model is a frozen
copy of the policy (start-of-training snapshot). CPU-only, deterministic,
synthetic-only.
"""

from __future__ import annotations

import copy
import hashlib
import json
import platform
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.alignment.data import PreferenceTriple, encode_response_only


def _response_log_probs(
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
) -> torch.Tensor:
    """Mean log-probability of the response tokens (labels != -100) per sequence.

    Args:
        model: decoder with forward(idx, targets) -> (logits, loss).
        input_ids: [batch, block] token ids.
        labels: [batch, block] with -100 on non-response positions.

    Returns:
        [batch] mean log-prob of response tokens per sequence.
    """
    logits, _ = model(input_ids, labels)  # logits: [batch, block, vocab]
    log_probs = F.log_softmax(logits, dim=-1)  # [batch, block, vocab]

    # Gather the log-prob of the labelled token at each position.
    gathered = log_probs.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)  # [batch, block]
    mask = (labels != -100).float()  # [batch, block]

    # Mask positions where labels == -100 (gather would give garbage there).
    gathered = gathered * mask
    response_lengths = mask.sum(dim=-1).clamp(min=1.0)
    return gathered.sum(dim=-1) / response_lengths


def dpo_train_step(
    model: nn.Module,
    reference: nn.Module,
    optimizer: torch.optim.Optimizer,
    triples: List[PreferenceTriple],
    corpus,
    *,
    block_size: int,
    batch_size: int,
    seed: int,
    beta: float = 0.1,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """One DPO training step over a random batch of preference triples.

    Both policy and reference run in no_grad-free mode for the forward passes
    (reference has no grads anyway since it's frozen), then the policy is
    stepped.

    Args:
        model: policy model (trained).
        reference: frozen reference model (start-of-training snapshot).
        optimizer: optimizer stepped once.
        triples: preference triples to sample from.
        corpus: alignment corpus (provides stoi vocab mapping).
        block_size: max sequence length.
        batch_size: number of triples per step.
        seed: RNG seed for batch sampling.
        beta: DPO temperature controlling KL deviation from reference.
        grad_clip: max gradient norm.

    Returns:
        Dict with ``loss``, ``chosen_reward``, ``rejected_reward``,
        ``reward_margin`` (chosen - rejected).
    """
    stoi = corpus.stoi
    rng = torch.Generator().manual_seed(seed)
    indices = torch.randint(0, len(triples), (batch_size,), generator=rng)

    chosen_inputs: List[List[int]] = []
    chosen_labels: List[List[int]] = []
    rejected_inputs: List[List[int]] = []
    rejected_labels: List[List[int]] = []

    for idx in indices.tolist():
        triple = triples[idx]
        prompt_ids, chosen_ids, rejected_ids = triple.to_ids(stoi)

        ci, cl = encode_response_only(prompt_ids, chosen_ids, block_size)
        ri, rl = encode_response_only(prompt_ids, rejected_ids, block_size)
        chosen_inputs.append(ci)
        chosen_labels.append(cl)
        rejected_inputs.append(ri)
        rejected_labels.append(rl)

    chosen_input_ids = torch.tensor(chosen_inputs, dtype=torch.long)
    chosen_labels_t = torch.tensor(chosen_labels, dtype=torch.long)
    rejected_input_ids = torch.tensor(rejected_inputs, dtype=torch.long)
    rejected_labels_t = torch.tensor(rejected_labels, dtype=torch.long)

    model.train()
    reference.eval()
    optimizer.zero_grad(set_to_none=True)

    with torch.no_grad():
        ref_chosen = _response_log_probs(reference, chosen_input_ids, chosen_labels_t)
        ref_rejected = _response_log_probs(
            reference, rejected_input_ids, rejected_labels_t
        )

    policy_chosen = _response_log_probs(model, chosen_input_ids, chosen_labels_t)
    policy_rejected = _response_log_probs(
        model, rejected_input_ids, rejected_labels_t
    )

    # DPO loss: log sigmoid( beta * ((ref_chosen - ref_rejected)
    #                                - (policy_chosen - policy_rejected)) )
    pi_logratios = policy_chosen - policy_rejected
    ref_logratios = ref_chosen - ref_rejected
    losses = -F.logsigmoid(beta * (ref_logratios - pi_logratios))
    loss = losses.mean()

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()

    chosen_reward = beta * (policy_chosen - ref_chosen)
    rejected_reward = beta * (policy_rejected - ref_rejected)

    return {
        "loss": float(loss.item()),
        "chosen_reward": float(chosen_reward.mean().item()),
        "rejected_reward": float(rejected_reward.mean().item()),
        "reward_margin": float((chosen_reward - rejected_reward).mean().item()),
    }


def dpo_train_run(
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
    """Run deterministic DPO for max_steps and return a run record.

    Mirrors lab/train/run.train_run in structure so DPO records can be
    fingerprinted and registered the same way as pretraining runs. The reference
    model is a frozen copy of the initial policy.
    """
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
        record = dpo_train_step(
            model,
            reference,
            optimizer,
            list(corpus.preference_triples),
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
        "experiment": "dpo",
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
