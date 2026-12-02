"""Multimodal (vision-language) fusion prototype.

A minimal synthetic multimodal backbone: a patch-based image encoder produces
visual tokens, which are fused with text tokens through cross-attention layers
in a pre-norm Transformer. No vision weights are pretrained and no real images
are used — inputs are synthetic token/patch ids. This is the substrate for
measuring multimodal fusion quality against a text-only baseline at matched
parameters; any cross-modal claim requires that ablation.

This is a research prototype for pilot-scale, synthetic-data experiments. It is
not evidence of a multimodal capability until validated against a matched
text-only baseline on held-out synthetic multimodal tasks.

All inputs are synthetic; no dataset is downloaded or materialized here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchImageEncoder(nn.Module):
    """Encode a synthetic image as a sequence of patch tokens.

    The image is a tensor of integer patch ids shaped
    [batch, grid_h, grid_w]; each patch id is embedded and combined with a
    learned 2D sinusoidal position encoding. Output is [batch, n_patches, d_model].

    Args:
        vocab_size: number of distinct patch ids.
        d_model: model dimension.
        grid_h / grid_w: patch grid dimensions.
    """

    def __init__(self, vocab_size: int, d_model: int, grid_h: int = 8, grid_w: int = 8) -> None:
        super().__init__()
        if vocab_size <= 0 or not isinstance(vocab_size, int):
            raise ValueError("vocab_size must be a positive integer")
        if d_model <= 0 or not isinstance(d_model, int):
            raise ValueError("d_model must be a positive integer")
        if grid_h <= 0 or grid_w <= 0:
            raise ValueError("grid dimensions must be positive")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_patches = grid_h * grid_w

        self.patch_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Parameter(
            torch.zeros(1, self.n_patches, d_model)
        )
        self._init_sinusoidal_positions()
        nn.init.normal_(self.patch_embedding.weight, mean=0.0, std=0.02)

    def _init_sinusoidal_positions(self) -> None:
        """Fixed 2D sinusoidal position encoding (deterministic, no params)."""
        pe = torch.zeros(1, self.n_patches, self.d_model)
        for i in range(self.grid_h):
            for j in range(self.grid_w):
                idx = i * self.grid_w + j
                for dim in range(0, self.d_model, 2):
                    freq = 1.0 / (10000.0 ** (dim / self.d_model))
                    pe[0, idx, dim] = math.sin(i * freq)
                    if dim + 1 < self.d_model:
                        pe[0, idx, dim + 1] = math.cos(j * freq)
        self.position_embedding = nn.Parameter(pe, requires_grad=False)

    def forward(self, patch_ids: torch.Tensor) -> torch.Tensor:
        """Encode patch ids into visual tokens.

        Args:
            patch_ids: [batch, grid_h, grid_w] long tensor of patch ids in
                [0, vocab_size).

        Returns:
            Visual tokens shaped [batch, n_patches, d_model].
        """
        if patch_ids.ndim != 3:
            raise ValueError("patch_ids must have shape [batch, grid_h, grid_w]")
        batch, gh, gw = patch_ids.shape
        if gh != self.grid_h or gw != self.grid_w:
            raise ValueError(
                f"patch grid {gh}x{gw} != expected {self.grid_h}x{self.grid_w}"
            )
        flat = patch_ids.reshape(batch, self.n_patches)
        tokens = self.patch_embedding(flat) + self.position_embedding
        return tokens

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Image encoder: every parameter is active on every token."""
        return self.num_params()


class CrossAttention(nn.Module):
    """Multi-head cross-attention: queries from one modality attend to keys/values
    from another. Causal mask is not applied (cross-modal attention is
    bidirectional within the attended context)."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0, causal: bool = False) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.causal = causal
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.kv_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self, query: torch.Tensor, kv: torch.Tensor
    ) -> torch.Tensor:
        """Attend query positions to kv positions.

        Args:
            query: [batch, n_query, d_model].
            kv: [batch, n_kv, d_model].

        Returns:
            [batch, n_query, d_model].
        """
        batch, n_query, _ = query.shape
        n_kv = kv.shape[1]
        q = self.q_proj(query).view(batch, n_query, self.n_head, self.head_dim).transpose(1, 2)
        k, v = self.kv_proj(kv).split(self.d_model, dim=2)
        k = k.view(batch, n_kv, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch, n_kv, self.n_head, self.head_dim).transpose(1, 2)
        weights = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            causal = torch.tril(torch.ones(n_query, n_kv, dtype=torch.bool, device=query.device))
            weights = weights.masked_fill(~causal.view(1, 1, n_query, n_kv), float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(batch, n_query, self.d_model)
        return self.resid_dropout(self.out_proj(out))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        return self.num_params()


class MultimodalBlock(nn.Module):
    """Pre-norm block: self-attention over text, then cross-attention to visual
    tokens, then MLP. Text tokens attend to the image; image is read-only."""

    def __init__(self, d_model: int, n_head: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.self_attn = CrossAttention(d_model, n_head, dropout, causal=True)
        self.ln_2 = nn.LayerNorm(d_model)
        self.cross_attn = CrossAttention(d_model, n_head, dropout)
        self.ln_3 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model, bias=False),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(
        self, text: torch.Tensor, visual: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Args:
            text: [batch, n_text, d_model].
            visual: [batch, n_visual, d_model] (read-only context).

        Returns:
            (text_out, visual): updated text tokens; visual unchanged.
        """
        text = text + self.dropout(self.self_attn(self.ln_1(text), self.ln_1(text)))
        text = text + self.dropout(self.cross_attn(self.ln_2(text), visual))
        text = text + self.dropout(self.mlp(self.ln_3(text)))
        return text, visual

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        return self.num_params()


class MultimodalDecoder(nn.Module):
    """Text decoder augmented with cross-modal visual context.

    Embeds text token ids, runs N multimodal blocks (self-attn -> cross-attn to
    visual -> MLP), and produces logits over the text vocabulary. Visual tokens
    come from a PatchImageEncoder and are not updated by the text path.

    Args:
        vocab_size: text vocabulary size.
        patch_vocab_size: image patch vocabulary size.
        d_model: model dimension.
        n_head: number of heads.
        n_layer: number of multimodal blocks.
        grid_h / grid_w: image patch grid.
        block_size: maximum text sequence length.
        dropout: dropout probability.
    """

    def __init__(
        self,
        vocab_size: int,
        patch_vocab_size: int,
        d_model: int = 128,
        n_head: int = 4,
        n_layer: int = 2,
        grid_h: int = 8,
        grid_w: int = 8,
        block_size: int = 64,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.d_model = d_model
        self.text_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.image_encoder = PatchImageEncoder(patch_vocab_size, d_model, grid_h, grid_w)
        self.blocks = nn.ModuleList(
            [MultimodalBlock(d_model, n_head, dropout) for _ in range(n_layer)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.text_embedding.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(
        self,
        idx: torch.Tensor,
        patch_ids: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
    ):
        """Run the multimodal decoder.

        Args:
            idx: text token ids [batch, n_text].
            patch_ids: optional image patch ids [batch, grid_h, grid_w]. If None,
                a zero visual context is used (text-only ablation).
            targets: optional text targets for cross-entropy loss.

        Returns:
            (logits, loss): logits [batch, n_text, vocab]; loss if targets given.
        """
        batch, n_text = idx.shape
        if n_text > self.block_size:
            raise ValueError("sequence longer than block_size")
        positions = torch.arange(n_text, device=idx.device)
        x = self.text_embedding(idx) + self.position_embedding(positions)[None, :, :]
        if patch_ids is None:
            visual = x.new_zeros(batch, self.image_encoder.n_patches, self.d_model)
        else:
            visual = self.image_encoder(patch_ids)
        for block in self.blocks:
            x, visual = block(x, visual)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(batch * n_text, -1), targets.reshape(batch * n_text))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, patch_ids: torch.Tensor | None = None):
        for _ in range(max_new_tokens):
            context = idx[:, -self.block_size:]
            logits, _ = self(context, patch_ids=patch_ids)
            next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
            idx = torch.cat((idx, next_token), dim=1)
        return idx

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        """Multimodal decoder: every parameter is active on every token."""
        return self.num_params()
