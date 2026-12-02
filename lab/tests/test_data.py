"""Property tests for lab/data/synthetic.py: determinism, splits, vocabulary,
fingerprint stability and factory behaviour."""

from __future__ import annotations

from lab.data.synthetic import (
    generate_corpus,
    markov_corpus,
    random_token_corpus,
    repeating_pattern_corpus,
)


def test_repeating_pattern_is_deterministic():
    first = repeating_pattern_corpus(seed=1, length=5000, block="abcd")
    second = repeating_pattern_corpus(seed=1, length=5000, block="abcd")
    assert first.text == second.text
    assert first.fingerprint == second.fingerprint


def test_different_seed_produces_different_corpus():
    first = repeating_pattern_corpus(seed=1, length=5000, block="abcd")
    second = repeating_pattern_corpus(seed=2, length=5000, block="abcd")
    assert first.text != second.text
    assert first.fingerprint["bytes_sha256"] != second.fingerprint["bytes_sha256"]


def test_split_is_positional_and_complete():
    corpus = repeating_pattern_corpus(seed=3, length=2000, val_fraction=0.1, test_fraction=0.1)
    assert corpus.train + corpus.val + corpus.test == corpus.text
    assert len(corpus.val) == int(len(corpus.text) * 0.1)
    assert len(corpus.test) == int(len(corpus.text) * 0.1)


def test_random_token_corpus_vocab_matches_tokens_drawn():
    corpus = random_token_corpus(seed=1, length=2000, vocab_size=16)
    ids = corpus.text.split()
    assert all(0 <= int(token_id) < 16 for token_id in ids)
    # Vocab is the set of token strings actually drawn (token-level, not character-level).
    assert corpus.vocab == tuple(sorted(set(ids)))
    assert corpus.vocab_size <= 16


def test_markov_corpus_local_dependency():
    corpus = markov_corpus(seed=1, length=5000, vocab_size=16, transition_stickiness=0.9)
    ids = [int(t) for t in corpus.train.split()]
    # With high stickiness, most transitions stay on the same token.
    same = sum(1 for i in range(1, len(ids)) if ids[i] == ids[i - 1])
    assert same / max(1, len(ids) - 1) > 0.5


def test_generate_corpus_factory_dispatches():
    assert generate_corpus("repeating_pattern", seed=1).kind == "repeating_pattern"
    assert generate_corpus("random_token", seed=1).kind == "random_token"
    assert generate_corpus("markov", seed=1).kind == "markov"
    try:
        generate_corpus("no_such_kind", seed=1)
    except ValueError:
        pass
    else:
        raise AssertionError("unknown kind should raise ValueError")


def test_fingerprint_is_stable_and_complete():
    corpus = repeating_pattern_corpus(seed=1, length=1000, block="wxyz")
    first = corpus.fingerprint
    second = corpus.fingerprint
    assert first == second
    required = {
        "kind", "seed", "params", "bytes_sha256", "characters_total",
        "train_characters", "val_characters", "test_characters", "vocab_size",
        "vocab_sha256", "split_method",
    }
    assert required <= set(first)
    assert len(first["bytes_sha256"]) == 64


def test_vocab_is_deterministic_and_sorted():
    corpus = random_token_corpus(seed=5, length=3000, vocab_size=20)
    assert corpus.vocab == tuple(sorted(corpus.vocab))
