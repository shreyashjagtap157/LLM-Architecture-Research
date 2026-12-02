"""Diagonal State-Space Model (SSM) mixer.

A subquadratic recurrent sequence-mixing alternative to dense softmax attention,
implementing a diagonal (per-channel) SSM in the S4 / S4D family:

    h_t = A_bar * h_{t-1} + B_bar * x_t     (discrete recurrent state)
    y_t = C * h_t + D * x_t                  (state readout + skip connection)

The state carries O(d_model) compressed history independent of sequence length,
enabling streaming inference with constant per-step state. The diagonal
structure keeps the recurrence elementwise per channel, so there is no
cross-channel mixing inside the state -- this is an approximation that must be
ablated against a dense attention baseline at matched parameters.

This is a research prototype for pilot-scale, synthetic-data experiments. It is
not evidence of a novel architecture until independently validated against
matched dense and SSM baselines.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class SSMMixer(nn.Module):
    """Diagonal (per-channel) SSM mixer with a skip connection.

    forward returns per-position outputs and the final recurrent state so the
    caller can snapshot, reset or branch the state explicitly.

    Args:
        d_model: model dimension.
        n_head: number of heads (d_model must be divisible by n_head). Each
            head carries an independent diagonal SSM over head_dim channels.
        dt: discrete time-step (fixed, in (0, 1]); controls how much of the
            current input mixes into the state versus retaining the prior state.
        a_init: initial value for the diagonal recurrence coefficient A, in
            (-1, 0) for a stable decaying memory.
        eps: floor for numerical safety in parameter transforms.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int = 1,
        dt: float = 1.0,
        a_init: float = -0.5,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if not isinstance(d_model, int) or isinstance(d_model, bool) or d_model <= 0:
            raise ValueError("d_model must be a positive integer")
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if not isinstance(dt, (int, float)) or isinstance(dt, bool) or not (0.0 < dt <= 1.0):
            raise ValueError("dt must be a float in (0, 1]")
        if not isinstance(a_init, (int, float)) or isinstance(a_init, bool) or not (-1.0 < a_init < 0.0):
            raise ValueError("a_init must be a float in (-1, 0) for a stable decay")
        if not isinstance(eps, (int, float)) or isinstance(eps, bool) or not (0.0 < eps < 1.0):
            raise ValueError("eps must be a float in (0, 1)")

        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.dt = float(dt)
        self.a_init = float(a_init)
        self.eps = float(eps)

        # Per-channel SSM parameters: [n_head, head_dim]
        # A (log-domain for stability): log(-A) so A stays in (-1, 0)
        self.a_log = nn.Parameter(torch.full((n_head, self.head_dim), -float(a_init)))
        # B (input->state), C (state->output), D (skip): [n_head, head_dim]
        self.b = nn.Parameter(torch.empty(n_head, self.head_dim))
        self.c = nn.Parameter(torch.empty(n_head, self.head_dim))
        self.d = nn.Parameter(torch.zeros(n_head, self.head_dim))

        # Input / output projections (same projection family as dense baseline).
        self.input_proj = nn.Linear(d_model, d_model, bias=False)
        self.output_proj = nn.Linear(d_model, d_model, bias=False)

        nn.init.normal_(self.b, mean=0.0, std=0.02)
        nn.init.normal_(self.c, mean=0.0, std=0.02)
        nn.init.normal_(self.input_proj.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.output_proj.weight, mean=0.0, std=0.02)

    def _a(self) -> torch.Tensor:
        """Recurrence coefficient A in (-1, 0), stable decaying memory."""
        return -torch.sigmoid(self.a_log)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one forward pass over a sequence.

        Args:
            x: input tensor shaped [batch, sequence, d_model].
            state: optional initial recurrent state shaped
                [batch, n_head, head_dim]; defaults to zeros.

        Returns:
            (output, final_state): output shaped [batch, sequence, d_model];
            final_state shaped [batch, n_head, head_dim].
        """
        batch, steps, _ = x.shape
        if state is None:
            state = x.new_zeros(batch, self.n_head, self.head_dim)

        a = self._a()  # [n_head, head_dim], in (-1, 0)
        dt = self.dt
        a_bar = torch.pow(a + self.eps, dt)  # discretized A: still in (-1, 0)
        b_bar = self.b * dt  # discretized B

        x_proj = self.input_proj(x).view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        # [batch, n_head, steps, head_dim]

        outputs = []
        for t in range(steps):
            x_t = x_proj[:, :, t, :]  # [batch, n_head, head_dim]
            # h_t = A_bar * h_{t-1} + B_bar * x_t
            state = a_bar * state + b_bar * x_t
            # y_t = C * h_t + D * x_t
            y_t = self.c * state + self.d * x_t
            outputs.append(y_t)

        y = torch.stack(outputs, dim=2).transpose(1, 2).reshape(batch, steps, self.d_model)
        y = self.output_proj(y)
        return y, state

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Diagonal SSM: every parameter is active on every token."""
        return self.num_params()

    def reset_state(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        """Return a zeroed recurrent state for a fresh sequence."""
        device = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.n_head, self.head_dim, device=device)
