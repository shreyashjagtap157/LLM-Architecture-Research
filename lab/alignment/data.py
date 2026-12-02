"""Synthetic alignment data generators.

Produces deterministic, in-memory (prompt, chosen, rejected) preference triples
and (prompt, response) SFT pairs from a small character-level vocabulary. No
downloads, no network, no real corpus. These are toy alignment datasets for
causality and regression checks — not human-preference data.

Every generator is a pure function of a seed and a small parameter set.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple

_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?\n"


def sha256_text(text: str) -> str:
    if isinstance(text, str):
        text = text.encode("utf-8")
    return hashlib.sha256(text).hexdigest()


@dataclass(frozen=True)
class AlignmentPair:
    """One supervised fine-tuning example: prompt -> target response."""

    prompt: str
    response: str

    def to_ids(self, stoi: Dict[str, int]) -> Tuple[List[int], List[int]]:
        """Encode prompt and response as id lists (character-level tokens)."""
        prompt_ids = [stoi[ch] for ch in self.prompt]
        response_ids = [stoi[ch] for ch in self.response]
        return prompt_ids, response_ids


@dataclass(frozen=True)
class PreferenceTriple:
    """One DPO example: prompt with a chosen and a rejected response."""

    prompt: str
    chosen: str
    rejected: str

    def to_ids(self, stoi: Dict[str, int]) -> Tuple[List[int], List[int], List[int]]:
        p = [stoi[ch] for ch in self.prompt]
        c = [stoi[ch] for ch in self.chosen]
        r = [stoi[ch] for ch in self.rejected]
        return p, c, r


@dataclass(frozen=True)
class AlignmentCorpus:
    """An in-memory synthetic alignment corpus with a stable fingerprint."""

    sft_pairs: Tuple[AlignmentPair, ...]
    preference_triples: Tuple[PreferenceTriple, ...]
    vocab: Tuple[str, ...]
    seed: int
    params: Dict[str, int]
    kind: str = "synthetic_alignment"

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @property
    def stoi(self) -> Dict[str, int]:
        return {ch: i for i, ch in enumerate(self.vocab)}

    @property
    def fingerprint(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "seed": self.seed,
            "params": dict(self.params),
            "vocab_size": self.vocab_size,
            "n_sft_pairs": len(self.sft_pairs),
            "n_preference_triples": len(self.preference_triples),
            "vocab_sha256": hashlib.sha256("".join(self.vocab).encode("utf-8")).hexdigest(),
        }


def _prompt_templates() -> Tuple[str, ...]:
    return (
        "What is the capital of {country}?",
        "Repeat after me: {phrase}",
        "Complete the pattern: {pattern}",
        "Is {number} even or odd?",
        "Translate to French: {phrase}",
        "Summarize: {text}",
        "Write a {kind} about {topic}.",
        "Solve: {equation}",
    )


def _fill(template: str, rng: random.Random) -> str:
    fills = {
        "country": ["France", "Japan", "Brazil", "Canada", "India"],
        "phrase": ["hello world", "foo bar baz", "the quick brown fox"],
        "pattern": ["1, 2, 3, ?", "a, b, c, ?", "x, y, z, ?"],
        "number": ["42", "17", "100", "7"],
        "text": ["The cat sat on the mat.", "A long time ago in a galaxy far away."],
        "kind": ["poem", "story", "email", "summary"],
        "topic": ["space", "cooking", "travel", "science"],
        "equation": ["2 + 2 = ?", "5 * 3 = ?", "10 - 4 = ?"],
    }
    result = template
    for key, options in fills.items():
        result = result.replace("{" + key + "}", rng.choice(options))
    return result


def generate_alignment_corpus(
    *,
    seed: int = 0,
    n_sft_pairs: int = 64,
    n_preference_triples: int = 64,
    max_response_len: int = 12,
    vocab_chars: str = _ALPHABET,
) -> AlignmentCorpus:
    """Generate a deterministic synthetic alignment corpus.

    SFT pairs are (filled template, short completion). Preference triples share
    a prompt with a "chosen" (longer, more complete) and "rejected" (shorter or
    lower-quality) completion so DPO has a signal to exploit.

    Args:
        seed: master RNG seed.
        n_sft_pairs: number of (prompt, response) SFT examples.
        n_preference_triples: number of (prompt, chosen, rejected) examples.
        max_response_len: max completion length in characters.
        vocab_chars: allowed character vocabulary.

    Returns:
        AlignmentCorpus with a stable fingerprint.
    """
    rng = random.Random(seed)
    templates = list(_prompt_templates())
    vocab = tuple(sorted(set(vocab_chars)))

    sft_pairs: List[AlignmentPair] = []
    for _ in range(n_sft_pairs):
        prompt = _fill(rng.choice(templates), rng)
        response_len = rng.randint(1, max_response_len)
        response = "".join(rng.choice(vocab) for _ in range(response_len))
        sft_pairs.append(AlignmentPair(prompt=prompt, response=response))

    preference_triples: List[PreferenceTriple] = []
    for _ in range(n_preference_triples):
        prompt = _fill(rng.choice(templates), rng)
        chosen_len = rng.randint(max_response_len // 2, max_response_len)
        rejected_len = rng.randint(1, max_response_len // 2)
        chosen = "".join(rng.choice(vocab) for _ in range(chosen_len))
        rejected = "".join(rng.choice(vocab) for _ in range(rejected_len))
        preference_triples.append(
            PreferenceTriple(prompt=prompt, chosen=chosen, rejected=rejected)
        )

    # Build the vocabulary from every character that actually appears in the
    # generated text so encode/decode never hits an unknown character.
    all_chars: set[str] = set()
    for pair in sft_pairs:
        all_chars.update(pair.prompt)
        all_chars.update(pair.response)
    for triple in preference_triples:
        all_chars.update(triple.prompt)
        all_chars.update(triple.chosen)
        all_chars.update(triple.rejected)
    vocab = tuple(sorted(all_chars))

    return AlignmentCorpus(
        sft_pairs=tuple(sft_pairs),
        preference_triples=tuple(preference_triples),
        vocab=vocab,
        seed=seed,
        params={
            "n_sft_pairs": n_sft_pairs,
            "n_preference_triples": n_preference_triples,
            "max_response_len": max_response_len,
        },
    )


def encode_response_only(
    prompt_ids: List[int],
    response_ids: List[int],
    block_size: int,
) -> Tuple[List[int], List[int]]:
    """Build an SFT training example where loss is computed on response tokens only.

    Concatenates prompt + response, pads/truncates to block_size, and returns
    (input_ids, labels) where labels are -100 (ignored) for prompt positions and
    the response token ids for response positions. Positions beyond block_size
    are truncated (prompt first, then response).

    Returns:
        (input_ids, labels) lists of length block_size.
    """
    input_ids = prompt_ids + response_ids
    labels = [-100] * len(prompt_ids) + response_ids

    if len(input_ids) > block_size:
        # Truncate from the front (drop prompt tokens first) to keep the end
        # (response) intact where possible.
        excess = len(input_ids) - block_size
        input_ids = input_ids[excess:]
        labels = labels[excess:]

    # Pad to block_size.
    pad = block_size - len(input_ids)
    if pad > 0:
        input_ids = input_ids + [0] * pad
        labels = labels + [-100] * pad

    return input_ids, labels
