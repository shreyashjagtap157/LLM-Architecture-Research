"""Efficient-attention hybrid block.

A pre-norm Transformer block whose mixer can be configured as dense softmax
attention, input-gated linear attention, or an interleaved hybrid (dense and
linear-attention layers alternating per block). This is the building block for
matched ablations that isolate the mixing lever while holding depth, width and
parameter budget constant.

The hybrid follows v10 section 4: dense attention layers provide exact
content-addressable retrieval at critical positions, while linear-attention
layers compress history into a recurrent state for subquadratic long-context
behavior. It is an approximation -- exact retrieval information can be lost in
the compressed linear-attention state -- so it must be ablated against a dense
baseline at matched parameters before any quality claim.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from lab.models.dense import CausalSelfAttention, MLP
from lab.models.linear_attn import LinearAttentionMixer


class HybridBlock(nn.Module):
    """Pre-norm block with a selectable mixer: dense, linear-attention or hybrid.

    In hybrid mode, blocks at even layer indices use dense attention and blocks
    at odd layer indices use linear attention, interleaving the two mixing rules
    per v10 section 4. The `mixer` argument fixes the mixer for every block in
    this instance; to build a true interleaved stack, alternate `HybridBlock`
    instances with different `mixer` values in the parent model.

    Args:
        d_model: model dimension.
        n_head: number of heads (d_model must be divisible by n_head).
        block_size: maximum sequence length (dense attention only).
        mixer: one of ``"dense"``, ``"linear"``. Selects the mixing rule for
            every block in this instance.
        dropout: dropout probability (applied in dense attention and MLP).
        eps: linear-attention state readout epsilon.
    """

    VALID_MIXERS = ("dense", "linear")

    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int = 128,
        mixer: str = "dense",
        dropout: float = 0.0,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if mixer not in self.VALID_MIXERS:
            raise ValueError(f"mixer must be one of {self.VALID_MIXERS!r}, got {mixer!r}")
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")

        self.d_model = d_model
        self.n_head = n_head
        self.block_size = block_size
        self.mixer = mixer

        self.ln_1 = nn.LayerNorm(d_model)
        if mixer == "dense":
            self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout)
            self.linear_attn = None
        else:
            self.attn = None
            self.linear_attn = LinearAttentionMixer(d_model, n_head, eps)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(
        self, x: torch.Tensor, state: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one block.

        Args:
            x: input tensor shaped [batch, sequence, d_model].
            state: optional linear-attention recurrent state shaped
                [batch, n_head, head_dim, head_dim]. Required (and updated) when
                mixer is ``"linear"``; ignored when mixer is ``"dense"``.

        Returns:
            (output, state): output shaped [batch, sequence, d_model]; state is
            the final linear-attention state when mixer is ``"linear"``, else
            None.
        """
        if self.mixer == "linear":
            if state is None:
                state = x.new_zeros(
                    x.shape[0], self.n_head, self.d_model // self.n_head, self.d_model // self.n_head
                )
            attn_out, state = self.linear_attn(self.ln_1(x), state)
        else:
            attn_out = self.attn(self.ln_1(x))
        x = x + attn_out
        x = x + self.mlp(self.ln_2(x))
        return x, state

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Hybrid block: every parameter is active on every token."""
        return self.num_params()


class HybridStack(nn.Module):
    """Stack of HybridBlock layers with optional interleaving.

    When ``interleave=True``, even-indexed layers use dense attention and
    odd-indexed layers use linear attention, producing the v10 section 4 hybrid
    (dense exact retrieval + linear recurrent compression). When
    ``interleave=False``, every layer uses the same mixer.

    The final linear-attention state is returned so callers can snapshot, reset
    or branch the recurrent state explicitly.

    Args:
        d_model: model dimension.
        n_head: number of heads (d_model must be divisible by n_head).
        n_layer: number of blocks.
        block_size: maximum sequence length (dense-attention layers only).
        interleave: when ``mixers`` is not given, alternate dense/linear by
            layer index (dense at even indices, linear at odd).
        mixer: one of ``"dense"``, ``"linear"``. Selects the mixing rule for
            every block when ``mixers`` is not given.
        dropout: dropout probability (applied in dense attention and MLP).
        eps: linear-attention state readout epsilon.
        mixers: optional explicit per-layer mixing schedule, one entry per
            layer, each in ``VALID_MIXERS``. Enables the v10 §4.3 schedule
            search (all-attention, recurrent-only, 1:1, 3:1, 7:1, ...).
            Takes precedence over ``interleave``/``mixer``.
    """

    VALID_MIXERS = ("dense", "linear")

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_layer: int,
        block_size: int = 128,
        interleave: bool = False,
        mixer: str = "dense",
        dropout: float = 0.0,
        eps: float = 1e-6,
        mixers: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.n_head = n_head
        self.n_layer = n_layer
        self.block_size = block_size
        self.interleave = interleave

        if mixers is not None:
            if len(mixers) != n_layer:
                raise ValueError("mixers must have one entry per layer")
            for name in mixers:
                if name not in self.VALID_MIXERS:
                    raise ValueError(
                        f"mixers entries must be one of {self.VALID_MIXERS!r}, got {name!r}"
                    )
            layer_mixers = list(mixers)
        elif interleave and mixer != "dense":
            raise ValueError("interleave requires mixer='dense' (per-layer mixer is chosen by index)")
        elif interleave:
            layer_mixers = ["dense" if i % 2 == 0 else "linear" for i in range(n_layer)]
        else:
            layer_mixers = [mixer] * n_layer
        self.mixers = layer_mixers
        self.blocks = nn.ModuleList(
            HybridBlock(d_model, n_head, block_size, layer_mixers[i], dropout, eps)
            for i in range(n_layer)
        )
        self.ln_f = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, states: list[torch.Tensor | None] | None = None
    ) -> tuple[torch.Tensor, list[torch.Tensor | None]]:
        """Run the stack.

        Each block maintains its own recurrent state (linear-attention blocks)
        or none (dense blocks); states are not shared between blocks, which
        preserves causality within each block.

        Args:
            x: input tensor shaped [batch, sequence, d_model].
            states: optional initial states, one per block. Linear-attention
                blocks use the state as their recurrent initial state; dense
                blocks ignore it. Defaults to zero states for every block.

        Returns:
            (output, final_states): output shaped [batch, sequence, d_model];
            final_states is a list (one entry per block) of the final
            linear-attention state for linear blocks, None for dense blocks.
        """
        if states is None:
            states = [None] * len(self.blocks)
        if len(states) != len(self.blocks):
            raise ValueError("states must have one entry per block")

        new_states: list[torch.Tensor | None] = []
        for block, block_state in zip(self.blocks, states):
            x, new_state = block(x, block_state)
            new_states.append(new_state)
        x = self.ln_f(x)
        return x, new_states

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Hybrid stack: every parameter is active on every token."""
        return self.num_params()
