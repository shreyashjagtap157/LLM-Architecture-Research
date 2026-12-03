"""Numeric fault-containment guards for model weights and activations.

Provides NaN/Inf detection that aborts instead of propagating corrupt values,
supporting GRADES.md SP-7 (software-level fault containment). All checks are
synthetic and CPU-local — no datasets or real corpora are touched here.
"""

from __future__ import annotations

from typing import Iterable

import torch


class NumericGuardError(ValueError):
    """Raised when a tensor contains NaN or Inf values that must not propagate."""


def assert_finite(tensor: torch.Tensor, name: str = "tensor") -> None:
    """Raise ``NumericGuardError`` if ``tensor`` contains NaN or Inf.

    Args:
        tensor: tensor to check.
        name: human-readable label used in the error message.

    Raises:
        NumericGuardError: if any element is NaN or +/-Inf.
    """
    if not torch.isfinite(tensor).all():
        bad = int((~torch.isfinite(tensor)).sum().item())
        raise NumericGuardError(
            f"{name} contains {bad} non-finite value(s) (NaN or Inf); "
            "aborting to prevent corrupt propagation"
        )


def assert_weights_finite(model: torch.nn.Module) -> None:
    """Check every parameter of ``model`` for NaN/Inf.

    Raises:
        NumericGuardError: if any parameter contains non-finite values.
    """
    for name, param in model.named_parameters():
        assert_finite(param, f"parameter {name}")


def assert_activations_finite(activations: Iterable[torch.Tensor], prefix: str = "activation") -> None:
    """Check a sequence of activation tensors for NaN/Inf.

    Raises:
        NumericGuardError: if any activation contains non-finite values.
    """
    for i, tensor in enumerate(activations):
        assert_finite(tensor, f"{prefix}[{i}]")


def dual_pass_agreement(
    model: torch.nn.Module,
    idx: torch.Tensor,
    tolerance: float = 1e-6,
) -> None:
    """Run the model twice on the same input and compare logits.

    Two forward passes with identical weights and input must produce identical
    logits; any mismatch indicates a fault (e.g. nondeterministic kernel,
    corrupted state, or weight corruption between passes).

    Args:
        model: model to run (must accept ``idx`` as first positional arg).
        idx: input token ids.
        tolerance: max absolute difference allowed between the two logits.

    Raises:
        NumericGuardError: if the two passes disagree beyond ``tolerance``.
    """
    model.eval()
    with torch.no_grad():
        logits_a, _ = model(idx)
        logits_b, _ = model(idx)
    diff = (logits_a - logits_b).abs().max().item()
    if diff > tolerance:
        raise NumericGuardError(
            f"dual-pass agreement failed: max abs diff {diff:.6e} > "
            f"tolerance {tolerance:.6e}; model is not deterministically reproducible"
        )
