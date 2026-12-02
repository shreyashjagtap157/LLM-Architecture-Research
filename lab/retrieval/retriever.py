"""Synthetic document retrieval.

Provides a small in-memory corpus of synthetic documents and a deterministic
shingle/term-frequency retriever. No embedding models, no downloads, no network.
Every query returns the same ranked results for the same corpus — fully
reproducible.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())]


def _shingles(text: str, n: int = 3) -> List[str]:
    tokens = _tokenize(text)
    return [" ".join(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class SyntheticDocument:
    """One synthetic document with a stable id and content."""

    doc_id: str
    title: str
    content: str

    @property
    def fingerprint(self) -> str:
        return sha256_text(f"{self.doc_id}\t{self.title}\t{self.content}")


@dataclass
class ShingleRetriever:
    """Deterministic shingle-based retriever over a synthetic corpus.

    Scores each document by the fraction of query shingles that appear in the
    document (Jaccard-like overlap), ranked by score then doc_id for tie-breaking.
    Pure function of the corpus — no learned embeddings, no randomness.
    """

    shingle_n: int = 3
    docs: List[SyntheticDocument] = field(default_factory=list)
    _doc_shingles: List[set] = field(default_factory=list, init=False, repr=False)
    _doc_id_to_index: Dict[str, int] = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self) -> None:
        self._doc_shingles = []
        self._doc_id_to_index = {}
        for index, doc in enumerate(self.docs):
            if doc.doc_id in self._doc_id_to_index:
                raise ValueError(f"duplicate doc_id: {doc.doc_id}")
            self._doc_id_to_index[doc.doc_id] = index
            self._doc_shingles.append(set(_shingles(doc.content, self.shingle_n)))

    def add(self, doc: SyntheticDocument) -> None:
        if doc.doc_id in self._doc_id_to_index:
            raise ValueError(f"duplicate doc_id: {doc.doc_id}")
        self._doc_id_to_index[doc.doc_id] = len(self.docs)
        self.docs.append(doc)
        self._doc_shingles.append(set(_shingles(doc.content, self.shingle_n)))

    def retrieve(
        self, query: str, top_k: int = 5
    ) -> List[Tuple[SyntheticDocument, float]]:
        """Return up to ``top_k`` (document, score) pairs ranked by shingle overlap.

        Score = fraction of query shingles present in the document.
        """
        query_shingles = set(_shingles(query, self.shingle_n))
        if not query_shingles:
            return []

        scored: List[Tuple[float, SyntheticDocument]] = []
        for doc, doc_shingles in zip(self.docs, self._doc_shingles):
            if not doc_shingles:
                continue
            overlap = len(query_shingles & doc_shingles)
            score = overlap / len(query_shingles)
            if score > 0:
                scored.append((score, doc))

        # Rank by score desc, then doc_id asc for deterministic tie-breaking.
        scored.sort(key=lambda item: (-item[0], item[1].doc_id))
        return [(doc, round(score, 6)) for score, doc in scored[:top_k]]

    def bm25_score(self, query: str, doc: SyntheticDocument) -> float:
        """BM25-like term-frequency score for a single document (diagnostic only).

        k1=1.5, b=0.75. Not used for ranking (kept as a controlled ablation
        reference). Pure function of query and document text.
        """
        k1, b = 1.5, 0.75
        query_terms = _tokenize(query)
        doc_tokens = _tokenize(doc.content)
        if not query_terms or not doc_tokens:
            return 0.0

        doc_len = len(doc_tokens)
        # Average doc length over the corpus.
        avg_len = (
            sum(len(_tokenize(d.content)) for d in self.docs) / max(1, len(self.docs))
            if self.docs
            else doc_len
        )
        tf: Dict[str, int] = {}
        for term in doc_tokens:
            tf[term] = tf.get(term, 0) + 1

        score = 0.0
        for term in query_terms:
            if term not in tf:
                continue
            numerator = tf[term] * (k1 + 1)
            denominator = tf[term] + k1 * (1 - b + b * doc_len / avg_len)
            score += numerator / denominator
        return score


def make_synthetic_corpus(seed: int = 0, n_docs: int = 20) -> List[SyntheticDocument]:
    """Generate a deterministic synthetic document corpus.

    Documents are short passages about fictional topics with a controlled
    vocabulary so retrieval has a stable signal. Pure function of seed.
    """
    import random

    rng = random.Random(seed)
    topics = [
        ("quantum computing", ["qubit", "superposition", "entanglement", "gate", "circuit"]),
        ("distributed systems", ["consensus", "replication", "shard", "leader", "fault"]),
        ("language models", ["token", "attention", "transformer", "layer", "weight"]),
        ("reinforcement learning", ["reward", "policy", "value", "agent", "environment"]),
        ("computer vision", ["pixel", "convolution", "feature", "image", "filter"]),
    ]
    docs: List[SyntheticDocument] = []
    for i in range(n_docs):
        topic, keywords = topics[i % len(topics)]
        n_words = rng.randint(20, 60)
        words: List[str] = []
        for _ in range(n_words):
            if rng.random() < 0.4:
                words.append(rng.choice(keywords))
            else:
                words.append(rng.choice(
                    ["the", "and", "of", "to", "a", "in", "is", "it", "that", "for"]
                ))
        content = " ".join(words)
        docs.append(
            SyntheticDocument(
                doc_id=f"doc-{i:03d}",
                title=f"{topic.title()} document {i}",
                content=content,
            )
        )
    return docs
