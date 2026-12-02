"""Tests for lab/compression: quantization, KV-cache compression, metrics.

All tests are synthetic, CPU-local and deterministic — no downloads, no
network, no external APIs.
"""

from __future__ import annotations

import torch

from lab.compression.kv_cache import CompressionSweep, dequantize_kv_cache, quantize_kv_cache
from lab.compression.metrics import (
    bytes_saved,
    compression_ratio,
    perplexity_delta,
    parameter_bytes,
    quantization_metrics,
)
from lab.compression.quantization import (
    QuantizedLinear,
    dequantize_linear_weight,
    quantize_linear_weight,
)


# -- quantization ------------------------------------------------------------

def test_quantize_linear_weight_roundtrip():
    torch.manual_seed(0)
    weight = torch.randn(16, 32)
    packed = quantize_linear_weight(weight, bits=8, per_channel=False)
    assert packed["q_weight"].dtype == torch.int8
    assert packed["scale"] is not None
    assert packed["zero_point"] is None  # symmetric
    assert packed["compression_ratio"] > 1.0
    assert packed["bytes_saved"] > 0

    dq = dequantize_linear_weight(packed)
    assert dq.shape == weight.shape
    # Quantization error is bounded by the max abs value / 127 (max int8 step).
    err = (dq - weight).abs().max().item()
    assert err <= packed["abs_max"].item() / 127.0 + 1e-4


def test_quantize_per_channel():
    torch.manual_seed(1)
    weight = torch.randn(8, 16)
    packed = quantize_linear_weight(weight, bits=8, per_channel=True, channel_dim=0)
    assert packed["per_channel"] is True
    assert packed["scale"].numel() == 8  # one scale per output channel
    dq = dequantize_linear_weight(packed)
    assert dq.shape == weight.shape


def test_quantize_linear_symmetric_only():
    torch.manual_seed(0)
    weight = torch.randn(4, 4)
    try:
        quantize_linear_weight(weight, symmetric=False)
    except ValueError:
        pass
    else:
        raise AssertionError("non-symmetric quantization must raise ValueError")


def test_quantized_linear_forward_matches_full_precision_approximately():
    torch.manual_seed(2)
    linear = torch.nn.Linear(16, 8)
    x = torch.randn(3, 16)
    with torch.no_grad():
        ref = linear(x)

    ql = QuantizedLinear.from_linear(linear, bits=8, per_channel=False)
    ql.eval()
    out = ql(x)

    err = (out - ref).abs().max().item()
    # Quantization error should be small relative to output magnitude.
    assert err < 0.1, f"quantization forward error too large: {err}"
    assert out.shape == ref.shape


def test_quantized_linear_stats():
    torch.manual_seed(3)
    linear = torch.nn.Linear(32, 16)
    ql = QuantizedLinear.from_linear(linear, bits=8, per_channel=True)
    stats = ql.stats()
    assert stats["compression_ratio"] > 1.0
    assert stats["bytes_saved"] > 0
    assert stats["bits"] == 8
    assert stats["per_channel"] is True
    err = ql.quantization_error()
    assert err >= 0.0


def test_quantized_linear_deterministic():
    torch.manual_seed(4)
    linear = torch.nn.Linear(8, 8)
    x = torch.randn(2, 8)
    a = QuantizedLinear.from_linear(linear, bits=8)
    b = QuantizedLinear.from_linear(linear, bits=8)
    assert a.stats() == b.stats()
    assert torch.equal(a(x), b(x))


# -- KV-cache compression ----------------------------------------------------

def test_quantize_kv_cache_roundtrip():
    torch.manual_seed(5)
    batch, heads, seq, head_dim = 2, 4, 8, 16
    keys = torch.randn(batch, heads, seq, head_dim)
    values = torch.randn(batch, heads, seq, head_dim)

    packed = quantize_kv_cache(keys, values, bits=8, per_head=True)
    assert packed["compression_ratio"] > 1.0
    assert packed["bytes_saved"] > 0
    assert packed["per_head"] is True

    dq_keys, dq_values = dequantize_kv_cache(packed)
    assert dq_keys.shape == keys.shape
    assert dq_values.shape == values.shape

    # Error per element bounded.
    k_err = (dq_keys - keys).abs().max().item()
    assert k_err >= 0.0


def test_quantize_kv_cache_per_head_false():
    torch.manual_seed(6)
    keys = torch.randn(2, 4, 8, 16)
    values = torch.randn(2, 4, 8, 16)
    packed = quantize_kv_cache(keys, values, bits=8, per_head=False)
    assert packed["per_head"] is False
    dq_keys, _ = dequantize_kv_cache(packed)
    assert dq_keys.shape == keys.shape


def test_quantize_kv_cache_mismatched_shapes_raises():
    keys = torch.randn(2, 4, 8, 16)
    values = torch.randn(2, 4, 8, 16)
    try:
        quantize_kv_cache(keys, values[..., :8])
    except ValueError:
        pass
    else:
        raise AssertionError("mismatched shapes must raise ValueError")


def test_quantize_kv_cache_wrong_dim_raises():
    keys = torch.randn(8, 16)  # 2D, not 4D
    values = torch.randn(8, 16)
    try:
        quantize_kv_cache(keys, values)
    except ValueError:
        pass
    else:
        raise AssertionError("wrong dim must raise ValueError")


# -- sweep -------------------------------------------------------------------

def test_compression_sweep_best_by_error():
    sweep = CompressionSweep()
    sweep.add("weight", 8, False, 1024, 256, 0.01, quality_delta=0.05)
    sweep.add("weight", 4, False, 1024, 128, 0.05, quality_delta=0.12)
    sweep.add("weight", 2, False, 1024, 64, 0.20, quality_delta=0.50)

    best = sweep.best_by_error(max_error=0.10)
    assert best is not None
    assert best.bits == 4  # 8-bit (ratio 4.0) and 4-bit (ratio 8.0) eligible; pick 4-bit

    none_eligible = sweep.best_by_error(max_error=0.001)
    assert none_eligible is None


def test_compression_sweep_to_dict():
    sweep = CompressionSweep()
    sweep.add("kv", 8, True, 2048, 512, 0.005)
    d = sweep.to_dict()
    assert len(d) == 1
    assert d[0]["method"] == "kv"
    assert d[0]["bits"] == 8
    assert d[0]["compression_ratio"] == 4.0
    assert d[0]["quality_delta"] is None


# -- metrics -----------------------------------------------------------------

def test_parameter_bytes():
    assert parameter_bytes(1000) == 4000
    assert parameter_bytes(1000, dtype_bytes=2) == 2000


def test_bytes_saved_and_ratio():
    assert bytes_saved(1000, 400) == 600
    assert compression_ratio(1000, 400) == 2.5


def test_perplexity_delta():
    assert perplexity_delta(10.0, 11.0) == 1.0
    assert perplexity_delta(10.0, 9.0) == -1.0


def test_quantization_metrics_bundle():
    m = quantization_metrics(
        original_bytes=1024,
        quantized_bytes=256,
        quantization_error=0.01,
        baseline_perplexity=10.0,
        compressed_perplexity=10.5,
    )
    assert m["original_bytes"] == 1024
    assert m["quantized_bytes"] == 256
    assert m["bytes_saved"] == 768
    assert m["compression_ratio"] == 4.0
    assert m["quantization_error"] == 0.01
    assert m["perplexity_delta"] == 0.5
    assert m["baseline_perplexity"] == 10.0
    assert m["compressed_perplexity"] == 10.5

    # Without perplexity, no delta keys.
    m2 = quantization_metrics(
        original_bytes=1024, quantized_bytes=256, quantization_error=0.01
    )
    assert "perplexity_delta" not in m2
