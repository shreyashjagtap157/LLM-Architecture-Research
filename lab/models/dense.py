"""Dense decoder-only Transformer baseline.

A minimal, self-contained decoder-only Transformer for pilot experiments and
baselines. Pre-norm blocks, learned positional embeddings, tied input/output
embeddings, causal attention. This is the dense reference against which hybrid
candidates (recurrent/SSM, MoE, adapters) are compared at matched parameters,
tokens and optimizer steps.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half: [x0, x1, ..., x_{d-2}, x_{d-1}] -> [-x1, x0, ..., -x_{d-1}, x_{d-2}]."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, positions: torch.Tensor,
               head_dim: int, base: float = 10000.0):
    """Apply rotary positional embeddings to query and key.

    RoPE rotates pairs of dimensions by position-dependent angles.  Adds no
    learnable parameters, so parameter count is identical to learned
    positional embeddings at matched width.  Strictly causal: position m only
    depends on itself, never on future positions.

    Args:
        q, k: [batch, n_head, steps, head_dim]
        positions: [steps]
        head_dim: per-head dimension (must be even)
        base: RoPE base frequency
    """
    steps = q.shape[2]
    inv_freq = 1.0 / (base ** (
        torch.arange(0, head_dim, 2, device=q.device).float() / head_dim
    ))
    angles = positions[:, None] * inv_freq[None, :]  # [steps, head_dim/2]
    cos = torch.cos(angles)[None, None, :, :]  # [1, 1, steps, head_dim/2]
    sin = torch.sin(angles)[None, None, :, :]
    q_pairs = q.view(*q.shape[:-1], head_dim // 2, 2)
    k_pairs = k.view(*k.shape[:-1], head_dim // 2, 2)
    q_rot = q_pairs * cos.unsqueeze(-1) + _rotate_half(q_pairs) * sin.unsqueeze(-1)
    k_rot = k_pairs * cos.unsqueeze(-1) + _rotate_half(k_pairs) * sin.unsqueeze(-1)
    return q_rot.view(q.shape), k_rot.view(k.shape)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int, block_size: int, dropout: float = 0.0,
                 use_rope: bool = False) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.use_rope = use_rope
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        if steps > self.causal_mask.shape[-1]:
            raise ValueError("sequence longer than block_size")
        query, key, value = self.c_attn(x).split(channels, dim=2)
        shape = (batch, steps, self.n_head, self.head_dim)
        query = query.view(shape).transpose(1, 2)
        key = key.view(shape).transpose(1, 2)
        value = value.view(shape).transpose(1, 2)

        if self.use_rope:
            positions = torch.arange(steps, device=x.device)
            query, key = apply_rope(query, key, positions, self.head_dim)

        weights = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :steps, :steps]
        weights = weights.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ value
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.resid_dropout(self.c_proj(out))


class MLP(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.fc = nn.Linear(d_model, 4 * d_model)
        self.proj = nn.Linear(4 * d_model, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.proj(F.gelu(self.fc(x))))


class RMSNorm(nn.Module):
    """Root-mean-square layer normalization (parameter-free alternative to
    LayerNorm).

    Normalizes by RMS instead of mean/variance, uses a single learnable gain
    parameter (no bias).  Fewer parameters than LayerNorm at matched width
    (d_model vs 2*d_model), commonly used in modern decoder architectures
    (e.g. LLaMA, PaLM).
    """

    def __init__(self, d_model: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


class SwiGLU(nn.Module):
    """SwiGLU feed-forward block (parameter-free gated alternative to GELU MLP).

    Splits the hidden projection into gate and value paths, applies SiLU to the
    gate, multiplies element-wise with the value, then projects down.  Roughly
    4/3 the parameters of a GELU MLP at matched width (2x hidden projection +
    down projection vs 1x hidden + down), widely used in modern decoder
    architectures (e.g. LLaMA, PaLM, PaLM 2).
    """

    def __init__(self, d_model: int, dropout: float = 0.0) -> None:
        super().__init__()
        hidden = 4 * d_model
        self.fc_gate = nn.Linear(d_model, hidden, bias=False)
        self.fc_val = nn.Linear(d_model, hidden, bias=False)
        self.proj = nn.Linear(hidden, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.fc_gate(x))
        val = self.fc_val(x)
        return self.dropout(self.proj(gate * val))


class Block(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int,
        dropout: float = 0.0,
        use_rope: bool = False,
        norm_type: str = "layer",
        mlp_type: str = "gelu",
    ) -> None:
        super().__init__()
        if norm_type == "layer":
            self.ln_1 = nn.LayerNorm(d_model)
            self.ln_2 = nn.LayerNorm(d_model)
        elif norm_type == "rms":
            self.ln_1 = RMSNorm(d_model)
            self.ln_2 = RMSNorm(d_model)
        else:
            raise ValueError(f"unknown norm_type: {norm_type!r}")
        self.attn = CausalSelfAttention(d_model, n_head, block_size, dropout,
                                        use_rope=use_rope)
        if mlp_type == "gelu":
            self.mlp = MLP(d_model, dropout)
        elif mlp_type == "swiglu":
            self.mlp = SwiGLU(d_model, dropout)
        else:
            raise ValueError(f"unknown mlp_type: {mlp_type!r}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class DenseDecoder(nn.Module):
    """Decoder-only Transformer: embedding -> N blocks -> norm -> lm_head.

    Supports configurable internals for ablation studies:

    - ``pos_encoding``: ``"learned"`` (default, learned position table) or
      ``"rope"`` (rotary positional embeddings, adds no parameters).
    - ``block_norm``: ``"layer"`` (default, LayerNorm) or ``"rms"`` (RMSNorm,
      single gain parameter, no bias).
    - ``block_mlp``: ``"gelu"`` (default, GELU MLP) or ``"swiglu"`` (gated
      linear unit, ~4/3 parameters of GELU MLP).
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 3,
        n_head: int = 4,
        d_model: int = 192,
        dropout: float = 0.0,
        pos_encoding: str = "learned",
        block_norm: str = "layer",
        block_mlp: str = "gelu",
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.pos_encoding = pos_encoding
        self.block_norm = block_norm
        self.block_mlp = block_mlp
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        if pos_encoding == "learned":
            self.position_embedding = nn.Embedding(block_size, d_model)
        elif pos_encoding == "rope":
            self.position_embedding = None  # RoPE adds no parameters
        else:
            raise ValueError(f"unknown pos_encoding: {pos_encoding!r}")
        use_rope = pos_encoding == "rope"
        self.blocks = nn.ModuleList(
            [Block(d_model, n_head, block_size, dropout, use_rope=use_rope,
                   norm_type=block_norm, mlp_type=block_mlp)
             for _ in range(n_layer)]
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
        x = self.token_embedding(idx)
        if self.pos_encoding == "learned":
            positions = torch.arange(steps, device=idx.device)
            x = x + self.position_embedding(positions)[None, :, :]
        # RoPE is applied inside each attention block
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
        """Dense model: every parameter is active on every token."""
        return self.num_params()


class GroupedQueryCausalAttention(nn.Module):
    """Grouped-query causal self-attention (v10 section 4.5).

    ``n_head`` query heads share ``n_kv_head`` key/value heads; each group of
    ``n_head // n_kv_head`` query heads attends to the same KV head.  When
    ``n_kv_head == n_head`` this is identical to multi-head attention; when
    ``n_kv_head < n_head`` it uses fewer KV parameters and a smaller KV cache
    at the cost of less expressive key/value capacity.  GQA is v10's
    lower-complexity attention baseline when KV-cache size is a constraint.

    Strictly causal: position t can only attend to positions <= t, so future
    tokens can never influence earlier routing or logits.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        if n_head % n_kv_head != 0:
            raise ValueError("n_head must be divisible by n_kv_head")
        if not (1 <= n_kv_head <= n_head):
            raise ValueError("n_kv_head must be in [1, n_head]")
        self.n_head = n_head
        self.n_kv_head = n_kv_head
        self.group_size = n_head // n_kv_head
        self.head_dim = d_model // n_head
        # Query projection: full d_model.  K/V projections are sized by the
        # smaller number of KV heads, which is where GQA saves parameters and
        # KV-cache bytes versus MHA.
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        self.kv_proj = nn.Linear(d_model, 2 * n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        if steps > self.causal_mask.shape[-1]:
            raise ValueError("sequence longer than block_size")
        query = self.q_proj(x).view(batch, steps, self.n_head, self.head_dim).transpose(1, 2)
        kv = self.kv_proj(x).view(batch, steps, self.n_kv_head, 2 * self.head_dim).transpose(1, 2)
        key, value = kv.chunk(2, dim=-1)
        # Expand each KV head to its group of query heads so Q/K/V shapes match.
        key = key.repeat_interleave(self.group_size, dim=1)
        value = value.repeat_interleave(self.group_size, dim=1)
        weights = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :steps, :steps]
        weights = weights.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ value
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.resid_dropout(self.c_proj(out))


class GQABlock(nn.Module):
    """Pre-norm block whose mixer is grouped-query attention."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        n_kv_head: int,
        block_size: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = GroupedQueryCausalAttention(d_model, n_head, n_kv_head, block_size, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class GQADecoder(nn.Module):
    """Decoder-only Transformer with a grouped-query attention mixer.

    Mirrors :class:`DenseDecoder` exactly except the mixer is
    ``GroupedQueryCausalAttention`` instead of multi-head attention.  Used for
    matched-parameter ablation of the GQA lever (v10 section 4.5 / section 11.3).
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 3,
        n_head: int = 4,
        n_kv_head: int = 1,
        d_model: int = 192,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [GQABlock(d_model, n_head, n_kv_head, block_size, dropout) for _ in range(n_layer)]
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
        """GQA model: every parameter is active on every token."""
        return self.num_params()


class MultiheadLatentAttention(nn.Module):
    """Multi-head latent attention (MLA) mixer (v10 section 4.5).

    Key/value states are compressed into a shared latent vector ``c_kv`` per
    position (dimension ``d_c``), then each query head derives its own key and
    value from that latent through low-rank ``d_c -> head_dim`` projections.
    The serving-time KV cache therefore stores ``d_c`` scalars per position
    instead of ``2 * d_model`` (key + value across all heads), which is MLA's
    memory-efficiency advantage.  Query is projected full-rank per head.

    Strictly causal: position ``t`` attends only to positions ``<= t``, so no
    future token can influence earlier logits.

    Args:
        d_model: model hidden width.
        n_head: number of query heads (d_model must be divisible by n_head).
        block_size: maximum sequence length.
        d_c: latent KV dimension.  Defaults to ``d_model // 2``; smaller values
            give smaller KV caches at the cost of less key/value expressivity.
        dropout: dropout probability.
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int,
        d_c: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.d_model = d_model
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.d_c = int(d_c if d_c is not None else max(1, d_model // 2))
        if not (1 <= self.d_c):
            raise ValueError("d_c must be a positive integer")

        # Query: full-rank per head.
        self.q_proj = nn.Linear(d_model, d_model, bias=True)
        # Shared latent KV compression: one c_kv per position.
        self.latent_kv = nn.Linear(d_model, self.d_c, bias=False)
        # Decompress the shared latent into per-head keys and values.
        self.decompress_k = nn.Linear(self.d_c, n_head * self.head_dim, bias=False)
        self.decompress_v = nn.Linear(self.d_c, n_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)
        mask = torch.tril(torch.ones(block_size, block_size, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, block_size, block_size), persistent=False)

    def _kv_from_latent(self, c_kv: torch.Tensor):
        """Derive per-head keys/values from the shared latent.

        Args:
            c_kv: [batch, steps, d_c] shared latent.
        Returns:
            (key, value) each [batch, n_head, steps, head_dim].
        """
        batch, steps, _ = c_kv.shape
        k = (
            self.decompress_k(c_kv)
            .view(batch, steps, self.n_head, self.head_dim)
            .transpose(1, 2)
        )
        v = (
            self.decompress_v(c_kv)
            .view(batch, steps, self.n_head, self.head_dim)
            .transpose(1, 2)
        )
        return k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, steps, channels = x.shape
        if steps > self.causal_mask.shape[-1]:
            raise ValueError("sequence longer than block_size")
        query = (
            self.q_proj(x)
            .view(batch, steps, self.n_head, self.head_dim)
            .transpose(1, 2)
        )
        c_kv = self.latent_kv(x)
        key, value = self._kv_from_latent(c_kv)
        weights = (query @ key.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = self.causal_mask[:, :, :steps, :steps]
        weights = weights.masked_fill(~mask, float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ value
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.resid_dropout(self.c_proj(out))

    def latent_bytes_per_position(self) -> int:
        """Latent KV-cache scalars stored per position (d_c)."""
        return self.d_c


class MLABlock(nn.Module):
    """Pre-norm block whose mixer is multi-head latent attention."""

    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int,
        d_c: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ln_1 = nn.LayerNorm(d_model)
        self.attn = MultiheadLatentAttention(d_model, n_head, block_size, d_c, dropout)
        self.ln_2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln_1(x))
        return x + self.mlp(self.ln_2(x))


class MLADecoder(nn.Module):
    """Decoder-only Transformer with a multi-head latent attention mixer.

    Mirrors :class:`DenseDecoder` exactly except the mixer is
    ``MultiheadLatentAttention`` instead of multi-head attention.  Used for the
    matched ablation of the MLA lever (v10 section 4.5 / section 11.3): MLA
    trades a small amount of key/value expressivity for a substantially smaller
    KV cache, so it is compared against dense/GQA at matched depth/width/d_model
    rather than matched parameter count (the parameter difference is itself the
    measured efficiency result).
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 3,
        n_head: int = 4,
        d_model: int = 192,
        d_c: int | None = None,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [MLABlock(d_model, n_head, block_size, d_c, dropout) for _ in range(n_layer)]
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
        """MLA model: every parameter is active on every token."""
        return self.num_params()

    def kv_cache_bytes_per_position(self) -> int:
        """Latent KV-cache scalars stored per position across all blocks."""
        return self.blocks[0].attn.latent_bytes_per_position() * len(self.blocks)
