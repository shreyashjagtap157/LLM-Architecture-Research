"""Linear-attention / recurrent sequence mixer.

A subquadratic sequence-mixing alternative to dense softmax attention, suitable
as the recurrent path of a hybrid backbone. Implements an input-gated linear
attention (delta-rule / fast-weight family) with a compact recurrent state:

    S_t = gate_t * S_{t-1} + (q_t * k_t^T) * v_t    (outer-product state update)
    y_t = normalize(S_t) @ q_t                        (state readout)

The state carries O(d_model^2) compressed history independent of sequence
length, enabling streaming inference with constant per-step state. It is an
approximation to content-addressable attention: exact retrieval information can
be lost in the compressed state, so it must be ablated against a dense
attention baseline at matched parameters before any quality claim.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LinearAttentionMixer(nn.Module):
    """Input-gated linear attention with a recurrent compressed state.

    forward returns per-position outputs and the final state so the caller can
    snapshot, reset or branch the recurrent state explicitly.

    Args:
        d_model: model dimension.
        n_head: number of heads (d_model must be divisible by n_head).
        eps: small constant for state readout normalization.
    """

    def __init__(self, d_model: int, n_head: int = 4, eps: float = 1e-6) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.eps = eps

        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.gate_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward pass over a sequence.

        Args:
            x: input tensor shaped [batch, sequence, d_model].
            state: optional initial recurrent state shaped
                [batch, n_head, head_dim, head_dim]; defaults to zeros.

        Returns:
            (output, final_state): output shaped [batch, sequence, d_model];
            final_state shaped [batch, n_head, head_dim, head_dim].
        """
        batch, steps, _ = x.shape
        if state is None:
            state = x.new_zeros(batch, self.n_head, self.head_dim, self.head_dim)

        q = self.q_proj(x).view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        gate = (
            torch.sigmoid(self.gate_proj(x))
            .view(batch, steps, self.n_head, self.head_dim)
            .transpose(1, 2)
        )

        outputs = []
        for t in range(steps):
            q_t = q[:, :, t, :]                      # [B, H, D]
            k_t = k[:, :, t, :]                      # [B, H, D]
            v_t = v[:, :, t, :]                      # [B, H, D]
            gate_t = gate[:, :, t, :]                # [B, H, D]

            # Outer-product state update: S_t = gate * S_{t-1} + q k^T v
            state = gate_t[:, :, :, None] * state + torch.einsum(
                "bhd,bhe,bhf->bhed", q_t, k_t, v_t
            )

            # Readout: y_t = S_t q_t / (||S_t||_1 + eps)  (per-head, causal)
            state_norm = state.abs().sum(dim=-1) + self.eps
            y_t = torch.einsum("bhed,bhd->bhe", state, q_t) / state_norm
            outputs.append(y_t)

        y = torch.stack(outputs, dim=2).transpose(1, 2).reshape(batch, steps, self.d_model)
        return self.out_proj(y), state

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Linear attention: every parameter is active on every token."""
        return self.num_params()

    def reset_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        """Return a zeroed recurrent state for a fresh sequence."""
        device = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.n_head, self.head_dim, self.head_dim, device=device)
