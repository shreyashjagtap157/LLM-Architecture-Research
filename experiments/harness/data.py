"""Corpus loading, positional splitting and fingerprinting."""

from __future__ import annotations

import dataclasses
import hashlib
import json
from pathlib import Path


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    return sha256_bytes(Path(path).read_bytes())


def split_text(text: str, val_fraction: float, test_fraction: float) -> tuple[str, str, str]:
    n = len(text)
    n_val = int(n * val_fraction)
    n_test = int(n * test_fraction)
    n_train = n - n_val - n_test
    if n_train <= 0:
        raise ValueError("empty training split")
    return text[:n_train], text[n_train:n_train + n_val], text[n_train + n_val:]


@dataclasses.dataclass(frozen=True)
class Corpus:
    text: str
    vocab: tuple[str, ...]
    train: str
    val: str
    test: str

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, text: str) -> list[int]:
        stoi = {ch: index for index, ch in enumerate(self.vocab)}
        try:
            return [stoi[ch] for ch in text]
        except KeyError as exc:
            raise ValueError(f"character {exc.args[0]!r} is absent from the vocabulary") from exc


def load_corpus(path: str | Path, val_fraction: float, test_fraction: float) -> Corpus:
    text = Path(path).read_text(encoding="utf-8")
    train, val, test = split_text(text, val_fraction, test_fraction)
    return Corpus(text=text, vocab=tuple(sorted(set(text))), train=train, val=val, test=test)


def fingerprint(corpus: Corpus, path: str | Path) -> dict:
    return {
        "path": str(path),
        "bytes_sha256": sha256_file(path),
        "text_sha256": sha256_text(corpus.text),
        "characters_total": len(corpus.text),
        "train_characters": len(corpus.train),
        "val_characters": len(corpus.val),
        "test_characters": len(corpus.test),
        "vocab_size": corpus.vocab_size,
        "vocab_sha256": sha256_text("".join(corpus.vocab)),
        "split_method": "positional train/val/test, no shuffle",
    }


def fingerprint_sha256(fp: dict) -> str:
    return sha256_text(json.dumps(fp, sort_keys=True, separators=(",", ":")))
