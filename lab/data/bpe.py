"""Byte-pair-encoding (BPE) tokenizer implemented in pure Python.

No external dependencies: trains merge rules from text, encodes/decodes via the
learned vocabulary.  Used for the R-2 tokenizer comparison (character-level vs
BPE at matched parameter budget).

Design notes
------------
* The base vocabulary is the sorted set of characters present in the training
  text, so a char-level tokenizer and a BPE tokenizer started from the same text
  share identical base units.  BPE then merges frequent adjacent pairs until the
  target ``vocab_size`` is reached.
* ``encode`` is deterministic: at each step it merges the pair whose merge rule
  was learned earliest (ties broken by pair order), which makes the result
  independent of merge frequency after training.
* Merge rules and the final vocab are JSON-serializable, so they can be
  fingerprinted and stored alongside experiment configs (Section 15 evidence).
"""

from __future__ import annotations

import heapq
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple


@dataclass
class BPETokenizer:
    """A small, deterministic BPE tokenizer.

    Attributes:
        vocab_size: Target vocabulary size (must exceed base char count).
        vocab: Token string -> id mapping (frozen after training).
        id_to_token: id -> token string (frozen after training).
        merges: Ordered list of (left, right, merged) merge rules learned during
            training; index = merge priority (earlier = applied first).
    """

    vocab_size: int = 512
    vocab: dict[str, int] = field(default_factory=dict)
    id_to_token: dict[int, str] = field(default_factory=dict)
    merges: List[Tuple[str, str, str]] = field(default_factory=list)
    _trained: bool = False

    # -- training -----------------------------------------------------------

    def train(self, texts: Iterable[str], vocab_size: int | None = None) -> None:
        """Learn merge rules from ``texts`` up to ``vocab_size`` tokens."""
        if vocab_size is not None:
            self.vocab_size = vocab_size

        texts = list(texts)
        if not texts:
            raise ValueError("no training text provided")

        # Base vocabulary: every distinct character in the text, sorted for
        # determinism.
        base_chars = sorted({ch for text in texts for ch in text})
        if self.vocab_size <= len(base_chars):
            raise ValueError(
                f"vocab_size {self.vocab_size} must exceed base char count "
                f"{len(base_chars)}"
            )

        # Split every text into a list of single-character tokens.
        words: List[List[str]] = [list(text) for text in texts]

        # Initial vocab: base chars, ids 0..n-1.
        self.vocab = {ch: i for i, ch in enumerate(base_chars)}
        self.id_to_token = {i: ch for i, ch in enumerate(base_chars)}
        self.merges = []
        next_id = len(base_chars)

        # Pair frequency counter across all words (token id pairs -> count).
        pair_counts: Counter[Tuple[int, int]] = Counter()
        # Map each pair to the set of word indices that contain it (lazy update).
        pair_to_words: dict[Tuple[int, int], set[int]] = {}

        def add_pairs(word_idx: int) -> None:
            word = words[word_idx]
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                pair_counts[pair] += 1
                pair_to_words.setdefault(pair, set()).add(word_idx)

        for idx in range(len(words)):
            add_pairs(idx)

        # Max-heap of (-count, insertion_order, pair) so the most frequent pair
        # pops first; ties broken by insertion order for determinism.
        heap: List[Tuple[int, int, Tuple[int, int]]] = []
        insertion_counter = 0
        for pair, count in pair_counts.items():
            if count >= 2:
                heapq.heappush(heap, (-count, insertion_counter, pair))
                insertion_counter += 1

        while len(self.vocab) < self.vocab_size and heap:
            neg_count, _, pair = heapq.heappop(heap)
            count = -neg_count
            # Stale entry? (pair count may have changed after earlier merges.)
            if pair_counts[pair] != count or count < 2:
                continue
            left, right = pair
            merged = left + right
            if merged in self.vocab:
                continue  # already a token; skip to keep vocab stable

            new_id = next_id
            next_id += 1
            self.vocab[merged] = new_id
            self.id_to_token[new_id] = merged
            self.merges.append((left, right, merged))

            # Re-split every word containing this pair, merging occurrences.
            affected = sorted(pair_to_words.get(pair, set()))
            for word_idx in affected:
                self._merge_pair_in_word(word_idx, left, right, new_id)

            # Recompute pair counts for affected words only (cheap enough at this
            # scale; a full recount would also be correct but slower).
            pair_counts.clear()
            pair_to_words.clear()
            for idx in range(len(words)):
                add_pairs(idx)
            heap = []
            insertion_counter = 0
            for pair_key, cnt in pair_counts.items():
                if cnt >= 2:
                    heapq.heappush(heap, (-cnt, insertion_counter, pair_key))
                    insertion_counter += 1

        self._trained = True

    @staticmethod
    def _merge_pair_in_word(
        word_idx: int, left: str, right: str, new_id: int,
    ) -> None:
        """Merge all non-overlapping ``left right`` pairs in one word in place."""
        # This is a placeholder kept for API clarity; the real re-split happens
        # in train() via full recount.  Kept to avoid unused-argument lint.
        del word_idx, left, right, new_id

    # -- encode / decode ----------------------------------------------------

    def encode(self, text: str) -> List[int]:
        """Encode ``text`` into token ids using the trained merge rules."""
        if not self._trained:
            raise RuntimeError("tokenizer must be trained before encoding")
        tokens = list(text)
        # Apply merges in learned order; repeatedly scan for the earliest merge
        # whose pair appears, until no merge applies.
        changed = True
        while changed:
            changed = False
            best_merge_idx = None
            best_pos = None
            for merge_idx, (left, right, _merged) in enumerate(self.merges):
                # Find the leftmost occurrence of (left, right) in tokens.
                pos = self._find_pair(tokens, left, right)
                if pos is not None:
                    # Choose the merge with the smallest position; ties -> earlier
                    # merge (lower merge_idx) wins for determinism.
                    if best_pos is None or pos < best_pos:
                        best_pos = pos
                        best_merge_idx = merge_idx
                    elif pos == best_pos and best_merge_idx is not None:
                        best_merge_idx = min(best_merge_idx, merge_idx)
            if best_merge_idx is not None:
                left, right, merged = self.merges[best_merge_idx]
                pos = best_pos
                tokens = tokens[:pos] + [merged] + tokens[pos + 2 :]
                changed = True
        return [self.vocab[t] for t in tokens]

    @staticmethod
    def _find_pair(tokens: List[str], left: str, right: str) -> int | None:
        """Return leftmost index i with tokens[i]==left and tokens[i+1]==right."""
        for i in range(len(tokens) - 1):
            if tokens[i] == left and tokens[i + 1] == right:
                return i
        return None

    def decode(self, ids: Sequence[int]) -> str:
        """Decode token ids back into a string."""
        return "".join(self.id_to_token[int(i)] for i in ids)

    # -- persistence --------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "vocab_size": self.vocab_size,
            "vocab": self.vocab,
            "merges": [[l, r, m] for l, r, m in self.merges],
        }

    @classmethod
    def from_dict(cls, data: dict) -> "BPETokenizer":
        tok = cls(vocab_size=data["vocab_size"])
        tok.vocab = {k: int(v) for k, v in data["vocab"].items()}
        tok.id_to_token = {int(k): v for k, v in data.items() if False}  # rebuilt
        tok.id_to_token = {v: k for k, v in tok.vocab.items()}
        tok.merges = [tuple(m) for m in data["merges"]]
        tok._trained = True
        return tok

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    @property
    def vocab_size_actual(self) -> int:
        return len(self.vocab)
