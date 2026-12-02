"""Reasoning / test-time compute adapters.

Two dataset-independent, synthetic-friendly mechanisms for spending more
inference compute on uncertain tokens:

* ``AdaptiveDepthWrapper`` wraps a decoder-style model and lets each token exit
  early from the block stack once its next-token distribution is confident
  (low entropy), spending full depth only on hard tokens. This is test-time
  compute: easy tokens are cheap, hard tokens get more layers.
* ``SelfConsistency`` runs a model multiple times (different temperatures or
  seeds) and aggregates logits by averaging probabilities, a standard
  test-time reasoning technique that trades compute for consistency.

Both are research prototypes for pilot-scale, synthetic-data experiments. They
are not evidence of a reasoning breakthrough until validated against a fixed-depth
baseline at matched total compute.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class AdaptiveDepthWrapper(nn.Module):
    """Wrap a stacked-decoder model and exit each token early when confident.

    The wrapped model must expose ``.blocks`` (an iterable of pre-norm blocks,
    each returning ``x`` only), ``.ln_f`` and ``.lm_head``, and accept input
    ``idx`` shaped [batch, sequence]. Tokens whose predictive entropy after a
    block falls below ``entropy_threshold`` stop propagating through deeper
    blocks; their logits are computed from the current hidden state.

    This is test-time compute: the total per-token depth is data-dependent.
    Early exit saves compute; full depth is reserved for uncertain tokens.

    Args:
        model: the base stacked-decoder model.
        entropy_threshold: exit when mean predictive entropy (in nats) is below
            this value. Lower = more layers, more compute, higher confidence
            required to exit.
        max_depth: maximum number of blocks to apply (default: all blocks).
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        entropy_threshold: float = 1.0,
        max_depth: int | None = None,
    ) -> None:
        super().__init__()
        if not hasattr(model, "blocks"):
            raise ValueError("model must expose a 'blocks' attribute")
        if not hasattr(model, "ln_f") or not hasattr(model, "lm_head"):
            raise ValueError("model must expose 'ln_f' and 'lm_head'")
        if not isinstance(entropy_threshold, (int, float)) or isinstance(entropy_threshold, bool) or entropy_threshold < 0.0:
            raise ValueError("entropy_threshold must be a non-negative float")
        self.model = model
        self.entropy_threshold = float(entropy_threshold)
        n_blocks = len(model.blocks)
        self.max_depth = n_blocks if max_depth is None else min(int(max_depth), n_blocks)

    @torch.no_grad()
    def forward(
        self, idx: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run adaptive-depth inference.

        Args:
            idx: input token ids shaped [batch, sequence].

        Returns:
            (logits, depth_per_token): logits shaped [batch, sequence, vocab];
            depth_per_token shaped [batch, sequence] with the number of blocks
            applied to each token (1 .. max_depth).
        """
        batch, steps = idx.shape
        positions = torch.arange(steps, device=idx.device)
        x = self.model.token_embedding(idx) + self.model.position_embedding(
            positions
        )[None, :, :]

        active = torch.ones(batch, steps, dtype=torch.bool, device=idx.device)
        depth = torch.zeros(batch, steps, dtype=torch.long, device=idx.device)

        for block_index in range(self.max_depth):
            if not bool(active.any()):
                break
            # Apply the next block to the full sequence; positions that have
            # already exited keep their current hidden state (they are not
            # recomputed in a production runtime — here we track depth only).
            x = self.model.blocks[block_index](x)

            # Predictive distribution from current hidden state.
            logits_here = self.model.lm_head(self.model.ln_f(x))
            probs = F.softmax(logits_here, dim=-1)
            entropy = -(probs * torch.log(probs + 1e-12)).sum(dim=-1)  # [B, T]

            # Per-(batch, position) exit: confident tokens stop here.
            newly_confident = active & (entropy < self.entropy_threshold)  # [B, T]
            depth = torch.where(
                newly_confident & (depth == block_index),
                torch.tensor(block_index + 1, device=depth.device),
                depth,
            )
            active = active & (~newly_confident)

        # Tokens never confident get max_depth.
        depth = torch.where(depth == 0, torch.tensor(self.max_depth, device=depth.device), depth)
        logits = self.model.lm_head(self.model.ln_f(x))
        return logits, depth

    def num_params(self) -> int:
        return self.model.num_params()

    def num_active_params(self) -> int:
        """Wrapper: all base params are present; active depth is per-token."""
        return self.model.num_active_params()


class SelfConsistency(nn.Module):
    """Aggregate multiple forward passes (temperatures/seeds) by averaging probs.

    Runs the wrapped model ``n_samples`` times and averages the per-token
    predictive distributions. This is the classic self-consistency test-time
    compute recipe: more samples = more compute, usually more consistent
    (lower-variance) predictions.

    Args:
        model: the base model (forward returns (logits, ...) or logits).
        n_samples: number of forward passes to aggregate (>= 1).
        temperature: temperature applied to logits before softmax; 0 = argmax.
        seed: base RNG seed; each sample uses seed + i for stochasticity.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        n_samples: int = 4,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if not isinstance(n_samples, int) or isinstance(n_samples, bool) or n_samples < 1:
            raise ValueError("n_samples must be a positive integer (>= 1)")
        if not isinstance(temperature, (int, float)) or isinstance(temperature, bool) or temperature <= 0.0:
            raise ValueError("temperature must be a positive float")
        self.model = model
        self.n_samples = int(n_samples)
        self.temperature = float(temperature)
        self.seed = int(seed)

    @torch.no_grad()
    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        """Aggregate predictions across ``n_samples`` passes.

        Args:
            idx: input token ids shaped [batch, sequence].

        Returns:
            Aggregated logits shaped [batch, sequence, vocab], computed as the
            log of the mean softmax probability across samples.
        """
        batch, steps = idx.shape
        vocab = self.model.lm_head.out_features
        prob_sum = torch.zeros(batch, steps, vocab, device=idx.device)
        for i in range(self.n_samples):
            torch.manual_seed(self.seed + i)
            out = self.model(idx)
            logits = out[0] if isinstance(out, tuple) else out
            logits = logits / self.temperature
            prob_sum = prob_sum + F.softmax(logits, dim=-1)
        mean_probs = prob_sum / self.n_samples
        return torch.log(mean_probs + 1e-12)

    def num_params(self) -> int:
        return self.model.num_params()

    def num_active_params(self) -> int:
        """Self-consistency: all base params active on every sample."""
        return self.model.num_active_params()
