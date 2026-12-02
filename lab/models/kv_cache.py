"""KV-cache inference attention for prefill/decode separation.

Standard inference optimization: during prefill, compute keys/values for the
entire prompt and store them in a preallocated buffer; during decode, compute
only the new token's key/value, append to the buffer, and attend over the
cached history. This makes decode O(1) per new token instead of O(sequence
length) and bounds KV memory at block_size * n_head * head_dim * 2 * bytes.

This is an inference-time optimization, not a change to the attention math:
cached attention produces identical logits to full recomputation (verified by
test). It is the substrate for measuring prefill throughput, decode latency
and KV-cache memory — all named in the laboratory's measurement targets.

All inputs are synthetic token ids; no dataset is materialized here.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class KVCache:
    """Preallocated key/value buffer for cached causal attention.

    Shapes: keys and values are [batch, n_head, max_seq, head_dim]. A write
    cursor tracks the next free position. The cache is fixed-size after
    construction, bounding KV memory.

    Args:
        batch_size: number of concurrent sequences.
        n_head: number of attention heads.
        head_dim: per-head dimension.
        max_seq: maximum sequence length the cache can hold.
        device: device for the buffers.
        dtype: dtype for the buffers.
    """

    def __init__(
        self,
        batch_size: int,
        n_head: int,
        head_dim: int,
        max_seq: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> None:
        if batch_size <= 0 or not isinstance(batch_size, int):
            raise ValueError("batch_size must be a positive integer")
        if n_head <= 0 or not isinstance(n_head, int):
            raise ValueError("n_head must be a positive integer")
        if head_dim <= 0 or not isinstance(head_dim, int):
            raise ValueError("head_dim must be a positive integer")
        if max_seq <= 0 or not isinstance(max_seq, int):
            raise ValueError("max_seq must be a positive integer")
        self.batch_size = batch_size
        self.n_head = n_head
        self.head_dim = head_dim
        self.max_seq = max_seq
        self.device = device
        self.dtype = dtype
        self.reset()

    def reset(self) -> None:
        """Clear the cache and reset the write cursor to zero."""
        self.k_cache = torch.zeros(
            self.batch_size, self.n_head, self.max_seq, self.head_dim,
            device=self.device, dtype=self.dtype,
        )
        self.v_cache = torch.zeros(
            self.batch_size, self.n_head, self.max_seq, self.head_dim,
            device=self.device, dtype=self.dtype,
        )
        self.cursor = 0

    @property
    def kv_memory_bytes(self) -> int:
        """Bytes occupied by a fully populated key+value cache."""
        return 2 * self.batch_size * self.n_head * self.max_seq * self.head_dim * self.k_cache.element_size()

    def seq_len(self) -> int:
        return self.cursor


class CachedCausalAttention(nn.Module):
    """Causal self-attention with an external KV cache (prefill/decode).

    forward operates in two modes:
    * prefill: ``x`` covers the whole prompt; keys/values are computed for all
      positions, written into the cache, and attention is over the cached
      prefix (causal). Returns logits for every position.
    * decode: ``x`` covers a single new position; its key/value is appended to
      the cache, and attention is over the full cached history up to and
      including the new position. Returns logits for the new position only.

    With an empty cache, prefill over a prompt then decode one token produces
    the same next-token logits as full recomputation over prompt+token (verified
    by test).

    Args:
        d_model: model dimension.
        n_head: number of heads (d_model must be divisible by n_head).
        block_size: maximum sequence length the cache supports.
        dropout: dropout probability (disabled in eval; set 0 for inference).
    """

    def __init__(
        self,
        d_model: int,
        n_head: int,
        block_size: int = 128,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if d_model % n_head != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.n_head = n_head
        self.head_dim = d_model // n_head
        self.block_size = block_size
        self.c_attn = nn.Linear(d_model, 3 * d_model)
        self.c_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_dropout = nn.Dropout(dropout)
        self.resid_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        cache: KVCache | None = None,
        *,
        prefill: bool = False,
    ) -> tuple[torch.Tensor, KVCache | None]:
        """Run cached causal attention.

        Args:
            x: input shaped [batch, sequence, d_model]. For decode, sequence
                should be 1 (one new token per batch item).
            cache: optional KVCache. If None, a fresh cache is created and
                returned (useful for standalone use).
            prefill: if True, treat x as a full prompt and write all
                keys/values to the cache; if True with a non-empty cache, the
                prompt is appended after the cached prefix.

        Returns:
            (output, cache): output shaped [batch, sequence, d_model];
            cache is the (possibly updated) KVCache.
        """
        batch, steps, channels = x.shape
        if cache is None:
            cache = KVCache(batch, self.n_head, self.head_dim, self.block_size)
        if steps + cache.cursor > self.block_size:
            raise ValueError("cached sequence would exceed block_size")

        query, key, value = self.c_attn(x).split(channels, dim=2)
        shape = (batch, steps, self.n_head, self.head_dim)
        query = query.view(shape).transpose(1, 2)
        key = key.view(shape).transpose(1, 2)
        value = value.view(shape).transpose(1, 2)

        # Write new keys/values into the cache at the cursor.
        cache.k_cache[:, :, cache.cursor : cache.cursor + steps] = key
        cache.v_cache[:, :, cache.cursor : cache.cursor + steps] = value
        total_seq = cache.cursor + steps
        cache.cursor = total_seq

        # Cached keys/values up to and including the new tokens.
        k_cached = cache.k_cache[:, :, :total_seq]
        v_cached = cache.v_cache[:, :, :total_seq]

        weights = (query @ k_cached.transpose(-2, -1)) / math.sqrt(self.head_dim)
        # Causal mask: query position i (absolute offset cursor-steps+i) may
        # attend only to key positions <= i.
        starts = cache.cursor - steps
        causal = torch.tril(
            torch.ones(steps, total_seq, dtype=torch.bool, device=x.device)
        )
        # Shift so row i attends columns 0..starts+i
        shift = torch.arange(steps, device=x.device).view(-1, 1)
        cols = torch.arange(total_seq, device=x.device).view(1, -1)
        causal = cols <= (starts + shift)
        weights = weights.masked_fill(~causal.view(1, 1, steps, total_seq), float("-inf"))
        weights = self.attn_dropout(F.softmax(weights, dim=-1))
        out = weights @ v_cached
        out = out.transpose(1, 2).contiguous().view(batch, steps, channels)
        return self.resid_dropout(self.c_proj(out)), cache

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        return self.num_params()


class KVCachedDecoder(nn.Module):
    """Decoder-only Transformer using cached causal attention for inference.

    Mirrors ``lab.models.dense.DenseDecoder`` but every block uses
    ``CachedCausalAttention`` with an external KV cache, supporting prefill
    and decode. Use ``reset_cache()`` to obtain a fresh cache for a new
    sequence.
    """

    def __init__(
        self,
        vocab_size: int,
        block_size: int = 128,
        n_layer: int = 3,
        n_head: int = 4,
        d_model: int = 192,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.block_size = block_size
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(block_size, d_model)
        self.blocks = nn.ModuleList(
            [
                nn.ModuleDict(
                    {
                        "ln_1": nn.LayerNorm(d_model),
                        "attn": CachedCausalAttention(d_model, n_head, block_size, dropout),
                        "ln_2": nn.LayerNorm(d_model),
                        "mlp": nn.Sequential(
                            nn.Linear(d_model, 4 * d_model),
                            nn.GELU(),
                            nn.Linear(4 * d_model, d_model, bias=False),
                        ),
                        "dropout": nn.Dropout(dropout),
                    }
                )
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

    def reset_caches(self, batch_size: int = 1, device: torch.device | None = None) -> list[KVCache]:
        """Return a fresh KV cache per block, sized for this decoder."""
        device = device or next(self.parameters()).device
        n_head = self.blocks[0]["attn"].n_head
        head_dim = self.blocks[0]["attn"].head_dim
        return [
            KVCache(batch_size, n_head, head_dim, self.block_size, device=device)
            for _ in self.blocks
        ]

    def reset_cache(self, batch_size: int = 1, device: torch.device | None = None) -> KVCache:
        """Return a fresh KV cache (single-block convenience wrapper)."""
        return self.reset_caches(batch_size, device)[0]

    def forward(
        self,
        idx: torch.Tensor,
        caches: list[KVCache] | None = None,
        *,
        prefill: bool = False,
        targets: torch.Tensor | None = None,
    ):
        batch, steps = idx.shape
        if caches is None:
            caches = self.reset_caches(idx.shape[0], idx.device)
        if len(caches) != len(self.blocks):
            raise ValueError("caches must have one entry per block")
        if steps + caches[0].cursor > self.block_size:
            raise ValueError("cached sequence would exceed block_size")
        positions = torch.arange(caches[0].cursor, caches[0].cursor + steps, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)[None, :, :]
        for block, cache in zip(self.blocks, caches):
            h = block["ln_1"](x)
            attn_out, cache = block["attn"](h, cache, prefill=prefill)
            x = x + block["dropout"](attn_out)
            x = x + block["dropout"](block["mlp"](block["ln_2"](x)))
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(batch * steps, -1), targets.reshape(batch * steps))
        return logits, loss, caches

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 0.0):
        """Autoregressive generation with a persistent KV cache per block.

        Prefills the prompt once, then decodes one token per step using the
        caches — each decode step attends only over the new token plus cached
        history.
        """
        caches = self.reset_caches(idx.shape[0], idx.device)
        # Prefill the full prompt.
        logits, _, caches = self(idx, caches, prefill=True)
        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :]
            if temperature <= 0.0:
                next_token = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_token), dim=1)
            logits, _, caches = self(next_token, caches, prefill=False)
        return idx

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def num_active_params(self) -> int:
        return self.num_params()
