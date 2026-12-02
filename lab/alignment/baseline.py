"""Reward-model-free alignment baselines.

Best-of-N / rejection sampling: generate N candidate responses per prompt with a
base model, score each with a synthetic reward function, and return the highest.
This is a deterministic, offline baseline that requires no preference data and no
gradient updates — useful as a control for SFT/DPO/KL runs.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import torch

from lab.alignment.data import AlignmentPair, AlignmentCorpus, encode_response_only


def _default_reward(response: str) -> float:
    if not response:
        return 0.0
    vowels = sum(1 for ch in response if ch.lower() in "aeiou")
    return 0.5 * len(response) + 0.1 * vowels


def best_of_n(
    model,
    corpus: AlignmentCorpus,
    *,
    block_size: int,
    n_candidates: int = 8,
    temperature: float = 0.0,
    seed: int = 0,
    reward_fn: Callable[[str], float] = _default_reward,
) -> List[Dict[str, object]]:
    """Best-of-N selection for each SFT prompt.

    For each prompt in the corpus, generate ``n_candidates`` responses by
    sampling/greedy decoding from the model, score each with ``reward_fn``, and
    return the highest-scoring response per prompt.

    Returns a list of dicts: {prompt, chosen_response, chosen_reward,
    all_rewards}. Deterministic for the same model, corpus and seed.
    """
    stoi = corpus.stoi
    itos = {i: ch for ch, i in stoi.items()}
    rng = torch.Generator().manual_seed(seed)

    results: List[Dict[str, object]] = []
    for pair in corpus.sft_pairs:
        prompt_ids, _ = pair.to_ids(stoi)
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long)

        candidate_responses: List[str] = []
        candidate_rewards: List[float] = []
        for _ in range(n_candidates):
            with torch.no_grad():
                generated = model.generate(
                    prompt_tensor, max_new_tokens=block_size, temperature=temperature
                )
            gen_ids = generated[0][len(prompt_ids) :].tolist()
            # Decode until first unknown/pad (0) or block end.
            response_chars = []
            for gid in gen_ids:
                if gid == 0 or gid >= len(itos):
                    break
                response_chars.append(itos[gid])
            response = "".join(response_chars)
            candidate_responses.append(response)
            candidate_rewards.append(reward_fn(response))

        best_idx = int(max(range(n_candidates), key=lambda i: candidate_rewards[i]))
        results.append(
            {
                "prompt": pair.prompt,
                "chosen_response": candidate_responses[best_idx],
                "chosen_reward": float(candidate_rewards[best_idx]),
                "all_rewards": [float(r) for r in candidate_rewards],
            }
        )

    return results
