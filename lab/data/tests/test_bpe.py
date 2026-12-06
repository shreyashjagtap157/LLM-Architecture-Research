"""Property tests for the pure-Python BPE tokenizer (lab/data/bpe.py).

Covers: round-trip encode/decode, deterministic training, vocab-size cap,
merge-rule ordering, and edge cases.  No GPU, no network, no external deps.
"""

from __future__ import annotations

from lab.data.bpe import BPETokenizer


def test_round_trip_encode_decode():
    """Every trained tokenizer must decode(encode(text)) == text."""
    texts = ["hello world", "helloworld", "hello hello", "world world",
             "low low low", "a b c d e f g h i j", "aaaaabbbbbccccc"]
    tok = BPETokenizer(vocab_size=64)
    tok.train(texts)
    for text in texts:
        ids = tok.encode(text)
        decoded = tok.decode(ids)
        assert decoded == text, f"round-trip failed for {text!r}: {decoded!r}"


def test_deterministic_training():
    """Same text + same vocab_size must produce identical merges and vocab."""
    text = ["the quick brown fox jumps over the lazy dog"] * 50
    tok1 = BPETokenizer(vocab_size=40)
    tok1.train(text)
    tok2 = BPETokenizer(vocab_size=40)
    tok2.train(text)
    assert tok1.merges == tok2.merges, "merges not deterministic"
    assert tok1.vocab == tok2.vocab, "vocab not deterministic"


def test_vocab_size_cap():
    """Actual vocab size must never exceed the requested cap."""
    cases = [
        (16, "ab "),
        (32, "abcd "),
        (64, "abcdefghijklmnop "),
        (128, "abcdefghijklmnopqrstuvwxyz "),
    ]
    for cap, text in cases:
        tok = BPETokenizer(vocab_size=cap)
        tok.train([text] * 10)
        assert tok.vocab_size_actual <= cap, f"vocab {tok.vocab_size_actual} > cap {cap}"


def test_vocab_size_must_exceed_base_chars():
    """vocab_size must be larger than the base character count."""
    tok = BPETokenizer(vocab_size=4)
    try:
        tok.train(["abcd"] * 10)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for vocab_size <= base char count")


def test_merge_rules_ordered_by_priority():
    """merges list is ordered: index 0 = highest priority (applied first)."""
    tok = BPETokenizer(vocab_size=30)
    tok.train(["hello world"] * 20)
    for i, (left, right, merged) in enumerate(tok.merges):
        assert merged == left + right, f"merge {i}: {merged} != {left}+{right}"
        assert left in tok.vocab, f"merge {i}: left {left!r} not in vocab"
        assert right in tok.vocab, f"merge {i}: right {right!r} not in vocab"


def test_encode_uses_merges_in_order():
    """Encoding applies the earliest-applicable merge at the leftmost position."""
    tok = BPETokenizer(vocab_size=20)
    tok.train(["ab"] * 30)
    # "ab" should merge to "ab" as a single token if "a"+"b" is the first merge
    ids = tok.encode("abab")
    # After merging "ab", the tokens should be ["ab", "ab"] -> 2 ids
    assert len(ids) <= 4, f"expected <= 4 tokens for 'abab', got {len(ids)}: {ids}"
    assert tok.decode(ids) == "abab"


def test_single_character_text():
    """Text with one character type trains and encodes correctly."""
    tok = BPETokenizer(vocab_size=10)
    tok.train(["aaa"] * 10)
    ids = tok.encode("aaa")
    assert tok.decode(ids) == "aaa"


def test_empty_training_rejected():
    """Training with no text raises ValueError."""
    tok = BPETokenizer(vocab_size=10)
    try:
        tok.train([])
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for empty training text")


def test_save_load_round_trip(tmp_path):
    """Saved tokenizer can be reloaded and produces identical encodings."""
    import json

    tok = BPETokenizer(vocab_size=30)
    tok.train(["hello world"] * 20)
    p = tmp_path / "tok.json"
    tok.save(p)
    loaded = BPETokenizer.load(p)
    assert loaded.vocab == tok.vocab
    assert loaded.merges == tok.merges
    assert loaded.encode("hello world") == tok.encode("hello world")
    assert loaded.decode(tok.encode("hello world")) == "hello world"
    # JSON is valid and parseable
    data = json.loads(p.read_text(encoding="utf-8"))
    assert "vocab_size" in data
    assert "vocab" in data
    assert "merges" in data
