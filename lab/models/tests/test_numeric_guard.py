"""Numeric guard tests — SP-7 fault containment.

All tests use synthetic in-memory models — no datasets are downloaded or
materialized.
"""

from __future__ import annotations

import torch

from lab.models.dense import DenseDecoder
from lab.models.numeric_guard import (
    NumericGuardError,
    assert_activations_finite,
    assert_finite,
    assert_weights_finite,
    dual_pass_agreement,
)


def test_assert_finite_passes_on_clean_tensor():
    assert_finite(torch.tensor([1.0, 2.0, 3.0]), "clean")


def test_assert_finite_raises_on_nan():
    try:
        assert_finite(torch.tensor([1.0, float("nan"), 3.0]), "bad")
    except NumericGuardError:
        pass
    else:
        raise AssertionError("assert_finite accepted NaN tensor")


def test_assert_finite_raises_on_inf():
    try:
        assert_finite(torch.tensor([1.0, float("inf"), 3.0]), "bad")
    except NumericGuardError:
        pass
    else:
        raise AssertionError("assert_finite accepted Inf tensor")


def test_assert_weights_finite_passes_on_clean_model():
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2, d_model=16)
    assert_weights_finite(model)


def test_assert_weights_finite_raises_on_nan_weight():
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2, d_model=16)
    with torch.no_grad():
        model.token_embedding.weight[0, 0] = float("nan")
    try:
        assert_weights_finite(model)
    except NumericGuardError:
        pass
    else:
        raise AssertionError("assert_weights_finite accepted NaN weight")


def test_assert_weights_finite_raises_on_inf_weight():
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2, d_model=16)
    with torch.no_grad():
        model.lm_head.weight[0, 0] = float("inf")
    try:
        assert_weights_finite(model)
    except NumericGuardError:
        pass
    else:
        raise AssertionError("assert_weights_finite accepted Inf weight")


def test_assert_activations_finite_passes_on_clean_activations():
    acts = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
    assert_activations_finite(acts, "layer")


def test_assert_activations_finite_raises_on_nan():
    acts = [torch.tensor([1.0, 2.0]), torch.tensor([float("nan"), 4.0])]
    try:
        assert_activations_finite(acts, "layer")
    except NumericGuardError:
        pass
    else:
        raise AssertionError("assert_activations_finite accepted NaN activation")


def test_dual_pass_agreement_passes_on_deterministic_model():
    model = DenseDecoder(vocab_size=16, block_size=8, n_layer=1, n_head=2, d_model=16).eval()
    idx = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.long)
    dual_pass_agreement(model, idx, tolerance=1e-6)


def test_dual_pass_agreement_raises_on_nondeterministic_model():
    """A callable that returns different logits on two calls should fail agreement."""

    class NondeterministicModel:
        """Wrapper that returns different logits on successive forward calls."""

        def __init__(self) -> None:
            self.call_count = 0

        def __call__(self, idx: torch.Tensor):
            self.call_count += 1
            logits = torch.zeros(1, idx.shape[1], 16)
            if self.call_count == 1:
                logits[0, 0, 0] = 1.0
            else:
                logits[0, 0, 0] = 2.0
            return logits, None

        def eval(self):
            return self

    model = NondeterministicModel()
    idx = torch.tensor([[1, 2, 3]], dtype=torch.long)
    try:
        dual_pass_agreement(model, idx, tolerance=1e-6)
    except NumericGuardError:
        pass
    else:
        raise AssertionError("dual_pass_agreement accepted disagreeing passes")
