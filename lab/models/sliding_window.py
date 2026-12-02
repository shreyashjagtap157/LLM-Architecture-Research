"""Sliding-window causal attention for long-context memory.

Restricts each position to attend only over the previous ``window_size`` tokens
(including itself), giving O(window_size * sequence_length) attention cost
instead of O(sequence_length^2). This is a standard long-context technique:
the model retains a bounded receptive field while scaling linearly with
sequence length. Information outside the window is not directly retrievable --
a deliberate tradeoff that must be ablated against full dense attention at
matched parameters before any quality claim.

This is a research prototype for pilot-scale, synthetic-data experiments. It is
not evidence of a novel architecture until independently validated against a
matched dense-attention baseline on long-context synthetic tasks.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SlidingWindowAttention(nn.Module):
    """Causal self-attention restricted to a sliding window of past positions.

    Position t attends to positions max(0, t - window_size + 1) .. t only. The
    window is causal (no future leakage) and local (bounded memory). Because
    every position has the same window size, attention is translation-invariant
    in the steady state -- unlike dense attention where early positions attend
    to fewer tokens.

    Args:
        d_model: model dimension.
        n_head: number of heads (d_model must be divisible by n_head).
        window_size: number of past positions each position attends to
            (>= 1). Larger windows approach dense attention; window_size=1 is
            purely local (each token attends only to itself).
        block_size: maximum sequence length supported.
        dropout: dropout probability on attention weights.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        window_size: int,
        block_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if not isinstance(window_size, int) or isinstance(window_size, bool) or window_size < 1:
            raise ValueError("window_size must be a positive integer (>= 1)")
        if window_size > block_size:
            raise ValueError("window_size must not exceed block_size")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.window_size = window_size
        self.block_size = block_size

        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

        # Causal lower-triangular mask, then keep only positions within the
        # sliding window. Position t may attend to s iff s <= t (causal) and
        # t - s < window_size (local), i.e. s >= t - window_size + 1.
        causal = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        local = torch.triu(
            torch.ones(block_size, block_size, dtype=torch.bool),
            diagonal=-(window_size - 1),
        )
        window_mask = causal & local
        self.register_buffer(
            "window_mask", window_mask.view(1, 1, block_size, block_size), persistent=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        if steps > self.window_mask.shape[-1]:
            raise ValueError("sequence longer than block_size")
        query, key, value = self.c_attn(x).split(channels, dim=2)
        shape = (batch, steps, self.n_head, self.head_dim)
        query = query.view(shape).transpose(1, 2)
        key = key.view(shape).transpose(1, 2)
        value = value.view(shape).transpose(1, 2)
        weights = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.window_mask[:, :, :steps, :steps]
        weights = weights.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ value
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.resid_dropout(self.c_proj(out))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Sliding-window attention: every parameter is active on every token."""
        return self.num_params()

    def receptive_field(self) -> int:
        """Number of past positions each position can attend to (the window)."""
        return self.window_size


class SlidingWindowBlock(nn.Module):
    """Pre-norm Transformer block using sliding-window attention instead of dense.

    Same structure as ``lab.models.dense.Block`` but with bounded-window
    attention so cost grows linearly with sequence length. Suitable as the
    long-context arm of a hybrid or as a standalone long-context baseline.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        window_size: int,
        block_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = SlidingWindowAttention(
            d_model, n_head, window_size, block_size, dropout
        )
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.ln_1(x)))
        return x + self.dropout(self.mlp(self.ln_2(x)))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        return self.num_params()


class SlidingWindowDecoder(nn.Module):
    """Decoder-only Transformer with sliding-window attention throughout.

    Mirrors ``lab.models.dense.DenseDecoder`` but every block uses bounded-window
    attention, so memory and compute grow linearly with sequence length rather
    than quadratically. Tied input/output embeddings, pre-norm blocks.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 3,
        n_head: int = 4,
        d_model: int = 192,
        window_size: int = 16,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.window_size = window_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [
                SlidingWindowBlock(d_model, n_head, window_size, block_size, dropout)
                for _ in range(n_layer)
            ]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.token_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        batch, steps = idx.shape
        if steps > self.block_size:
            raise ValueError("sequence longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(batch * steps, -1), targets.reshape(batch * steps))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.0):
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size:]
            logits, _ = self(context)
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
        return idx

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Sliding-window decoder: every parameter is active on every token."""
        return self.num_params()
