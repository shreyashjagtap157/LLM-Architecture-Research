"""Deterministic synthetic corpora for pilot experiments.

All generators are pure functions of a seed and a small parameter set: the same
seed and parameters always produce identical bytes, vocabulary and splits.  No
files are downloaded and no network is accessed.  These are intentionally toy
corpora for causality checks, architecture smoke tests and regressions — not
language models of real text.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

_VOCAB_CHARS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?\n"


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class SyntheticCorpus:
    """An in-memory synthetic corpus with a stable fingerprint."""

    text: str
    vocab: Tuple[str, ...]
    train: str
    val: str
    test: str
    kind: str
    seed: int
    params: Dict[str, int]

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        """Encode text into token ids using this corpus's vocabulary.

        For character-level corpora (repeating_pattern) each character is a
        token; for whitespace-joined token corpora (random_token, markov) each
        whitespace-separated token is a token.  Tries character-level first,
        then falls back to whitespace tokenization so both families encode
        correctly.
        """
        stoi = {token: index for index, token in enumerate(self.vocab)}
        try:
            return [stoi[piece] for piece in text]
        except KeyError:
            tokens = text.split()
            try:
                return [stoi[token] for token in tokens]
            except KeyError as exc:
                raise ValueError(
                    f"piece {exc.args[0]!r} is absent from the vocabulary"
                ) from exc

    @property
    def fingerprint(self) -> Dict[str, object]:
        return {
            "kind": self.kind,
            "seed": self.seed,
            "params": dict(self.params),
            "bytes_sha256": sha256_bytes(self.text.encode("utf-8")),
            "characters_total": len(self.text),
            "train_characters": len(self.train),
            "val_characters": len(self.val),
            "test_characters": len(self.test),
            "vocab_size": self.vocab_size,
            "vocab_sha256": hashlib.sha256("".join(self.vocab).encode("utf-8")).hexdigest(),
            "split_method": "positional train/val/test, no shuffle",
        }


def _split(text: str, val_fraction: float, test_fraction: float) -> Tuple[str, str, str]:
    n = len(text)
    n_val = int(n * val_fraction)
    n_test = int(n * test_fraction)
    n_train = n - n_val - n_test
    if n_train <= 0:
        raise ValueError("val and test fractions leave an empty training split")
    return text[:n_train], text[n_train : n_train + n_val], text[n_train + n_val :]


def repeating_pattern_corpus(
    *,
    seed: int = 0,
    length: int = 10_000,
    block: str = "abcd",
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> SyntheticCorpus:
    """A repeating block pattern (deterministic, compressible)."""
    rng = random.Random(seed)
    repeats = (length + len(block) - 1) // len(block)
    text = (block * repeats)[:length]
    # Lightly jitter with the RNG so different seeds differ, but deterministically.
    chars = list(text)
    for i in range(len(chars)):
        if rng.random() < 0.02:
            chars[i] = rng.choice(_VOCAB_CHARS)
    text = "".join(chars)
    vocab = tuple(sorted(set(text)))
    train, val, test = _split(text, val_fraction, test_fraction)
    return SyntheticCorpus(
        text=text,
        vocab=vocab,
        train=train,
        val=val,
        test=test,
        kind="repeating_pattern",
        seed=seed,
        params={"length": length, "block_len": len(block)},
    )


def random_token_corpus(
    *,
    seed: int = 0,
    length: int = 10_000,
    vocab_size: int = 32,
    separator: str = " ",
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> SyntheticCorpus:
    """A sequence of randomly drawn token ids rendered as whitespace text."""
    if vocab_size < 2:
        raise ValueError("vocab_size must be at least 2")
    rng = random.Random(seed)
    tokens = [str(rng.randrange(vocab_size)) for _ in range(length)]
    text = separator.join(tokens)
    vocab = tuple(sorted(set(tokens)))
    train, val, test = _split(text, val_fraction, test_fraction)
    return SyntheticCorpus(
        text=text,
        vocab=vocab,
        train=train,
        val=val,
        test=test,
        kind="random_token",
        seed=seed,
        params={"length": length, "vocab_size": vocab_size},
    )


def markov_corpus(
    *,
    seed: int = 0,
    length: int = 10_000,
    vocab_size: int = 16,
    transition_stickiness: float = 0.7,
    separator: str = " ",
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
) -> SyntheticCorpus:
    """A first-order Markov chain over token ids (local dependency structure)."""
    if vocab_size < 2:
        raise ValueError("vocab_size must be at least 2")
    if not 0.0 <= transition_stickiness <= 1.0:
        raise ValueError("transition_stickiness must be in [0, 1]")
    rng = random.Random(seed)
    tokens: List[str] = [str(rng.randrange(vocab_size))]
    for _ in range(length - 1):
        current = int(tokens[-1])
        if rng.random() < transition_stickiness:
            nxt = current
        else:
            nxt = rng.randrange(vocab_size - 1)
            if nxt >= current:
                nxt += 1
        tokens.append(str(nxt))
    text = separator.join(tokens)
    vocab = tuple(sorted(set(tokens)))
    train, val, test = _split(text, val_fraction, test_fraction)
    return SyntheticCorpus(
        text=text,
        vocab=vocab,
        train=train,
        val=val,
        test=test,
        kind="markov",
        seed=seed,
        params={"length": length, "vocab_size": vocab_size},
    )


def generate_corpus(
    kind: str,
    *,
    seed: int = 0,
    length: int = 10_000,
    val_fraction: float = 0.1,
    test_fraction: float = 0.1,
    **kwargs: int,
) -> SyntheticCorpus:
    """Factory for synthetic corpora by kind name."""
    if kind == "repeating_pattern":
        return repeating_pattern_corpus(
            seed=seed, length=length, val_fraction=val_fraction, test_fraction=test_fraction, **kwargs
        )
    if kind == "random_token":
        return random_token_corpus(
            seed=seed, length=length, val_fraction=val_fraction, test_fraction=test_fraction, **kwargs
        )
    if kind == "markov":
        return markov_corpus(
            seed=seed, length=length, val_fraction=val_fraction, test_fraction=test_fraction, **kwargs
        )
    raise ValueError(f"unknown synthetic corpus kind: {kind!r}")
