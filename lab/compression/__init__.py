"""Compression primitives for the lab.

CPU-local, deterministic, synthetic-only. No network, no downloads, no global
installs. Provides:

* linear-layer quantization (per-tensor and per-channel INT8 symmetric,
  dequantize-on-load) with error tracking — see :mod:`lab.compression.quantization`;
* KV-cache compression (per-head INT8 quantization of cached keys/values) —
  see :mod:`lab.compression.kv_cache`;
* quality-vs-compression comparison helpers (perplexity delta, parameter bytes
  saved) — see :mod:`lab.compression.metrics`.

All inputs are synthetic tensors — no real model weights or corpora.
"""

from lab.compression.kv_cache import (
    CompressionResult,
    CompressionSweep,
    dequantize_kv_cache,
    quantize_kv_cache,
)
from lab.compression.metrics import (
    bytes_saved,
    compression_ratio,
    perplexity_delta,
    parameter_bytes,
)
from lab.compression.quantization import (
    QuantizedLinear,
    dequantize_linear_weight,
    quantize_linear_weight,
)

__all__ = [
    "QuantizedLinear",
    "dequantize_linear_weight",
    "quantize_linear_weight",
    "quantize_kv_cache",
    "dequantize_kv_cache",
    "CompressionResult",
    "CompressionSweep",
    "parameter_bytes",
    "bytes_saved",
    "compression_ratio",
    "perplexity_delta",
]
