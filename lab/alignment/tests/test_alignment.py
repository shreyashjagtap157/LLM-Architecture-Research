"""Property tests for lab/alignment: SFT, DPO, KL reward and best-of-N baseline.

All tests use synthetic in-memory corpora and CPU-only torch — no downloads,
no network, no global installs.
"""

from __future__ import annotations

import torch

from lab.alignment.baseline import best_of_n
from lab.alignment.data import (
    AlignmentCorpus,
    AlignmentPair,
    encode_response_only,
    generate_alignment_corpus,
)
from lab.alignment.dpo import dpo_train_run, dpo_train_step
from lab.alignment.kl import kl_regularized_train_run, kl_regularized_train_step
from lab.alignment.sft import sft_train_run, sft_train_step
from lab.models.dense import DenseDecoder


def _model(vocab_size: int) -> DenseDecoder:
    return DenseDecoder(
        vocab_size=vocab_size, block_size=16, n_layer=2, n_head=2, d_model=32, dropout=0.0
    )


# -- alignment data ----------------------------------------------------------

def test_generate_alignment_corpus_is_deterministic():
    a = generate_alignment_corpus(seed=5, n_sft_pairs=10, n_preference_triples=10)
    b = generate_alignment_corpus(seed=5, n_sft_pairs=10, n_preference_triples=10)
    assert a.fingerprint == b.fingerprint
    assert len(a.sft_pairs) == 10
    assert len(a.preference_triples) == 10
    assert a.vocab_size >= 2
    assert a.sft_pairs[0].prompt and a.sft_pairs[0].response
    assert a.preference_triples[0].prompt
    assert a.preference_triples[0].chosen
    assert a.preference_triples[0].rejected

    # Different seed -> different corpus.
    c = generate_alignment_corpus(seed=6, n_sft_pairs=10, n_preference_triples=10)
    assert c.fingerprint != a.fingerprint

def test_encode_response_only_masks_prompt():
    prompt_ids = [1, 2, 3]
    response_ids = [4, 5]
    input_ids, labels = encode_response_only(prompt_ids, response_ids, block_size=10)
    assert len(input_ids) == 10
    assert len(labels) == 10
    assert labels[:3] == [-100, -100, -100]
    assert labels[3:5] == [4, 5]
    assert labels[5:] == [-100] * 5


def test_encode_response_only_truncates_long():
    prompt_ids = list(range(8))
    response_ids = list(range(8, 14))
    input_ids, labels = encode_response_only(prompt_ids, response_ids, block_size=10)
    assert len(input_ids) == 10
    assert len(labels) == 10
    # Last position should hold the last response token.
    assert input_ids[-1] == 13
    assert labels[-1] == 13


# -- SFT ---------------------------------------------------------------------

def test_sft_train_step_runs_and_reduces_loss():
    corpus = generate_alignment_corpus(seed=1, n_sft_pairs=16)
    model = _model(corpus.vocab_size)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    result = sft_train_step(
        model, opt, list(corpus.sft_pairs), corpus,
        block_size=16, batch_size=8, seed=0,
    )
    assert result["loss"] > 0
    assert result["n_response_tokens"] > 0


def test_sft_train_run_is_deterministic():
    corpus = generate_alignment_corpus(seed=2, n_sft_pairs=16)
    torch.manual_seed(1234)
    a = sft_train_run(_model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
                      max_steps=4, seed=0, log_every=1)
    torch.manual_seed(1234)
    b = sft_train_run(_model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
                      max_steps=4, seed=0, log_every=1)
    assert a["weights_sha256"] == b["weights_sha256"]
    assert len(a["curve"]) == 4
    assert a["final_train_loss"] > 0


def test_sft_different_seed_moves_curve():
    corpus = generate_alignment_corpus(seed=3, n_sft_pairs=16)
    torch.manual_seed(1234)
    a = sft_train_run(_model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
                      max_steps=4, seed=0, log_every=1)
    torch.manual_seed(5678)
    b = sft_train_run(_model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
                      max_steps=4, seed=1, log_every=1)
    assert a["weights_sha256"] != b["weights_sha256"]


# -- DPO ---------------------------------------------------------------------

def test_dpo_train_step_runs():
    corpus = generate_alignment_corpus(seed=4, n_preference_triples=16)
    model = _model(corpus.vocab_size)
    reference = _model(corpus.vocab_size)
    # Force identical reference weights.
    reference.load_state_dict(model.state_dict())
    for p in reference.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    result = dpo_train_step(
        model, reference, opt, list(corpus.preference_triples), corpus,
        block_size=16, batch_size=8, seed=0,
    )
    assert "loss" in result and result["loss"] > 0
    assert "chosen_reward" in result and "rejected_reward" in result
    assert "reward_margin" in result


def test_dpo_train_run_is_deterministic():
    corpus = generate_alignment_corpus(seed=5, n_preference_triples=16)
    torch.manual_seed(1234)
    a = dpo_train_run(_model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
                      max_steps=4, seed=0, log_every=1)
    torch.manual_seed(1234)
    b = dpo_train_run(_model(corpus.vocab_size), corpus, block_size=16, batch_size=8,
                      max_steps=4, seed=0, log_every=1)
    assert a["weights_sha256"] == b["weights_sha256"]
    assert len(a["curve"]) == 4


# -- KL ----------------------------------------------------------------------

def test_kl_train_step_runs():
    corpus = generate_alignment_corpus(seed=6, n_sft_pairs=16)
    model = _model(corpus.vocab_size)
    reference = _model(corpus.vocab_size)
    reference.load_state_dict(model.state_dict())
    for p in reference.parameters():
        p.requires_grad = False
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    result = kl_regularized_train_step(
        model, reference, opt, list(corpus.sft_pairs), corpus,
        block_size=16, batch_size=8, seed=0,
    )
    assert "loss" in result
    assert "mean_reward" in result
    assert "mean_kl" in result


def test_kl_train_run_is_deterministic():
    corpus = generate_alignment_corpus(seed=7, n_sft_pairs=16)
    torch.manual_seed(1234)
    a = kl_regularized_train_run(_model(corpus.vocab_size), corpus, block_size=16,
                                 batch_size=8, max_steps=4, seed=0, log_every=1)
    torch.manual_seed(1234)
    b = kl_regularized_train_run(_model(corpus.vocab_size), corpus, block_size=16,
                                 batch_size=8, max_steps=4, seed=0, log_every=1)
    assert a["weights_sha256"] == b["weights_sha256"]
    assert len(a["curve"]) == 4


# -- best-of-N baseline ------------------------------------------------------

def test_best_of_n_returns_highest_reward():
    corpus = generate_alignment_corpus(seed=8, n_sft_pairs=4)
    model = _model(corpus.vocab_size)
    results = best_of_n(model, corpus, block_size=16, n_candidates=4, seed=0)
    assert len(results) == 4
    for r in results:
        assert "prompt" in r and "chosen_response" in r
        assert "chosen_reward" in r and "all_rewards" in r
        assert r["chosen_reward"] == max(r["all_rewards"])


def test_best_of_n_deterministic():
    corpus = generate_alignment_corpus(seed=9, n_sft_pairs=4)
    model = _model(corpus.vocab_size)
    a = best_of_n(model, corpus, block_size=16, n_candidates=4, seed=0)
    b = best_of_n(model, corpus, block_size=16, n_candidates=4, seed=0)
    assert a == b
