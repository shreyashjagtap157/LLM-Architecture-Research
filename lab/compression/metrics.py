"""Compression quality/efficiency metrics helpers.

CPU-local, deterministic, synthetic-only.
"""

from __future__ import annotations

import math
from typing import Dict, Optional


def parameter_bytes(num_params: int, dtype_bytes: int = 4) -> int:
    """Total bytes for ``num_params`` parameters of a given dtype size."""
    return int(num_params) * int(dtype_bytes)


def bytes_saved(original_bytes: int, quantized_bytes: int) -> int:
    """Bytes saved by compression."""
    return int(original_bytes) - int(quantized_bytes)


def compression_ratio(original_bytes: int, quantized_bytes: int) -> float:
    """original / quantized byte ratio (>= 1 means compression)."""
    return float(original_bytes) / max(1, int(quantized_bytes))


def perplexity_delta(baseline_ppl: float, compressed_ppl: float) -> float:
    """Delta perplexity = compressed - baseline (positive = worse)."""
    return float(compressed_ppl) - float(baseline_ppl)


def quantization_metrics(
    *,
    original_bytes: int,
    quantized_bytes: int,
    quantization_error: float,
    baseline_perplexity: Optional[float] = None,
    compressed_perplexity: Optional[float] = None,
) -> Dict[str, object]:
    """Bundle the standard compression metrics into one dict."""
    result: Dict[str, object] = {
        "original_bytes": int(original_bytes),
        "quantized_bytes": int(quantized_bytes),
        "bytes_saved": bytes_saved(original_bytes, quantized_bytes),
        "compression_ratio": round(compression_ratio(original_bytes, quantized_bytes), 4),
        "quantization_error": float(quantization_error),
    }
    if baseline_perplexity is not None and compressed_perplexity is not None:
        result["perplexity_delta"] = round(
            perplexity_delta(baseline_perplexity, compressed_perplexity), 6
        )
        result["baseline_perplexity"] = float(baseline_perplexity)
        result["compressed_perplexity"] = float(compressed_perplexity)
    return result
