"""KV-cache compression: per-head INT8 quantization of cached keys/values.

Deterministic for the same input cache. CPU-only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import torch

from lab.compression.quantization import (
    dequantize_linear_weight,
    quantize_linear_weight,
)


def quantize_kv_cache(
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    bits: int = 8,
    per_head: bool = True,
) -> Dict[str, Any]:
    """Quantize a KV cache to INT8 symmetric per head.

    keys/values: [batch, heads, seq, head_dim]. Quantizes per head (channel_dim
    = 0 over the flattened batch*heads dim) so each (batch, head) gets its own
    scale. Returns packed dicts and total bytes saved vs float32 storage.
    """
    if keys.shape != values.shape:
        raise ValueError("keys and values must have the same shape")
    if keys.dim() != 4:
        raise ValueError("keys/values must be [batch, heads, seq, head_dim]")

    batch, heads, seq, head_dim = keys.shape

    def _pack(tensor: torch.Tensor) -> Dict[str, Any]:
        flat = tensor.reshape(batch * heads, seq, head_dim)
        packed = quantize_linear_weight(
            flat,
            bits=bits,
            symmetric=True,
            per_channel=per_head,
            channel_dim=0,
        )
        packed["shape"] = list(tensor.shape)
        return packed

    k_packed = _pack(keys)
    v_packed = _pack(values)

    original = keys.numel() * 4 + values.numel() * 4
    quantized = k_packed["quantized_bytes"] + v_packed["quantized_bytes"]

    return {
        "keys": k_packed,
        "values": v_packed,
        "bits": bits,
        "per_head": per_head,
        "shape": [batch, heads, seq, head_dim],
        "original_bytes": int(original),
        "quantized_bytes": int(quantized),
        "bytes_saved": int(original - quantized),
        "compression_ratio": float(original / max(1, quantized)),
    }


def dequantize_kv_cache(packed: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
    """Reconstruct float32 keys/values from a quantize_kv_cache dict."""
    keys = dequantize_linear_weight(packed["keys"]).reshape(packed["shape"])
    values = dequantize_linear_weight(packed["values"]).reshape(packed["shape"])
    return keys, values


@dataclass
class CompressionResult:
    """Outcome of a quality-vs-compression comparison."""

    method: str
    bits: int
    per_channel_or_head: bool
    original_bytes: int
    quantized_bytes: int
    bytes_saved: int
    compression_ratio: float
    quantization_error: float
    quality_delta: Optional[float] = None  # e.g. perplexity delta vs baseline


@dataclass
class CompressionSweep:
    """Runs a quantization sweep over a list of bit widths and reports results."""

    results: List[CompressionResult] = field(default_factory=list)

    def add(
        self,
        method: str,
        bits: int,
        per_channel_or_head: bool,
        original_bytes: int,
        quantized_bytes: int,
        quantization_error: float,
        quality_delta: Optional[float] = None,
    ) -> None:
        self.results.append(
            CompressionResult(
                method=method,
                bits=bits,
                per_channel_or_head=per_channel_or_head,
                original_bytes=original_bytes,
                quantized_bytes=quantized_bytes,
                bytes_saved=original_bytes - quantized_bytes,
                compression_ratio=float(original_bytes / max(1, quantized_bytes)),
                quantization_error=quantization_error,
                quality_delta=quality_delta,
            )
        )

    def best_by_error(self, max_error: float) -> Optional[CompressionResult]:
        """Best (highest compression) result whose quantization error <= max_error."""
        eligible = [r for r in self.results if r.quantization_error <= max_error]
        if not eligible:
            return None
        return max(eligible, key=lambda r: r.compression_ratio)

    def to_dict(self) -> List[Dict[str, Any]]:
        return [
            {
                "method": r.method,
                "bits": r.bits,
                "per_channel_or_head": r.per_channel_or_head,
                "original_bytes": r.original_bytes,
                "quantized_bytes": r.quantized_bytes,
                "bytes_saved": r.bytes_saved,
                "compression_ratio": round(r.compression_ratio, 4),
                "quantization_error": round(r.quantization_error, 8),
                "quality_delta": None if r.quality_delta is None else round(r.quality_delta, 6),
            }
            for r in self.results
        ]
