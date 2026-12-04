"""Integrated hybrid decoder model (embedding + HybridStack + lm_head).

A complete, trainable decoder-only model whose sequence mixer is the v10 §4
hybrid stack: each layer is either dense exact-retrieval attention or
input-gated linear-attention (recurrent compression), selected by a static
per-layer schedule.  Tied input/output embeddings, pre-norm blocks, causal
mixing and greedy/temperature generation with explicit recurrent-state carry.

This is the hybrid counterpart of ``lab.models.dense.DenseDecoder`` and the
model-construction target for ``lab.models.build_model`` (§5.3).  It is the
dense control's peer for matched-parameter ablations (§11.3) and for §5 Level
2/3 SLM training: the SLM exercises the actual hybrid components rather than
falling back to the conventional dense baseline.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lab.models.hybrid_block import HybridStack


class HybridDecoder(nn.Module):
    """Decoder-only hybrid model: embedding -> HybridStack -> norm -> lm_head.

    Args:
        vocab_size: vocabulary size.
        block_size: maximum sequence length (dense-attention layers only).
        n_layer: number of hybrid blocks.
        n_head: number of heads (d_model must be divisible by n_head).
        d_model: model hidden width.
        dropout: dropout probability (applied in dense attention and MLP).
        schedule: optional per-layer mixing schedule, one entry per layer,
            each in ``HybridStack.VALID_MIXERS``.  When omitted, every layer
            uses ``mixer`` (or alternates dense/linear when ``interleave``).
        interleave: alternate dense/linear by layer index when ``schedule``
            is not given.
        mixer: mixing rule for every layer when ``schedule`` is not given
            and ``interleave`` is False.
        eps: linear-attention state readout epsilon.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 3,
        n_head: int = 4,
        d_model: int = 192,
        dropout: float = 0.0,
        schedule: list[str] | None = None,
        interleave: bool = False,
        mixer: str = "dense",
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.stack = HybridStack(
            d_model,
            n_head,
            n_layer,
            block_size,
            interleave=interleave,
            mixer=mixer,
            dropout=dropout,
            eps=eps,
            mixers=schedule,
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

    def _run_stack(self, x: torch.Tensor, states: list[torch.Tensor | None] | None = None):
        """Run the hybrid stack, returning (hidden, final_states)."""
        return self.stack(x, states)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run one forward pass over a full sequence.

        Each training sequence starts from a zero recurrent state, so sequences
        are independent and causality is preserved within the sequence.
        """
        batch, steps = idx.shape
        if steps > self.block_size:
            raise ValueError("sequence longer than block_size")
        positions = torch.arange(steps, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        hidden, _states = self._run_stack(x)
        hidden = self.ln_f(hidden)
        logits = self.lm_head(hidden)
        loss: torch.Tensor | None = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(batch * steps, -1), targets.reshape(batch * steps))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.0):
        """Greedy or temperature-sampled autoregressive generation.

        The recurrent state is carried across generation steps so history is
        compressed into the linear-attention state rather than recomputed.
        Position ids restart at zero for each generation step, matching the
        dense decoder's per-window generation convention.
        """
        idx = idx.clone()
        # Prime the recurrent state from the prompt (causal within the call).
        _, states = self._run_stack(self.token_embedding(idx)
                                    + self.position_embedding(torch.arange(idx.shape[1], device=idx.device))[None, :, :])
        for _ in range(max_new_tokens):
            last = idx[:, -1:]
            pos = torch.zeros((1,), dtype=torch.long, device=idx.device)
            x = self.token_embedding(last) + self.position_embedding(pos)[None, :, :]
            hidden, states = self._run_stack(x, states)
            hidden = self.ln_f(hidden)
            logits = self.lm_head(hidden)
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
        """Hybrid decoder: every parameter is active on every token."""
        return self.num_params()

    def reset_states(self, batch_size: int = 1, device: torch.device | None = None) -> list[torch.Tensor | None]:
        """Return zero recurrent states for a fresh batch of sequences.

        One entry per block: a zero tensor for linear-attention blocks,
        ``None`` for dense-attention blocks.  Use this to scope state to the
        correct conversation/document and to avoid cross-sequence leakage
        (§7.1).
        """
        if device is None:
            device = next(self.parameters()).device
        states: list[torch.Tensor | None] = []
        for block in self.stack.blocks:
            if block.mixer == "linear":
                states.append(block.linear_attn.reset_state(batch_size, device))
            else:
                states.append(None)
        return states
