"""Linear-layer quantization: per-tensor and per-channel INT8 symmetric,
dequantize-on-load. Deterministic for the same input weight. CPU-only.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _scale_zero_point(
    tensor: torch.Tensor,
    *,
    bits: int = 8,
    symmetric: bool = True,
    per_channel: bool = False,
    channel_dim: int = 0,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Compute quantization scale (and zero point) for a tensor.

    Returns (scale, zero_point_or_None, min_or_max_abs) so callers can audit
    the chosen range. For symmetric quantization zero_point is None.
    """
    qmax = 2 ** (bits - 1) - 1

    if per_channel:
        reduce_dims = [d for d in range(tensor.dim()) if d != channel_dim]
        abs_max = tensor.abs().amax(dim=reduce_dims, keepdim=True)
        scale = abs_max / qmax
        scale = scale.clamp(min=1e-8)
        zero_point = None
    else:
        abs_max = tensor.abs().amax()
        scale = abs_max / qmax
        scale = scale.clamp(min=1e-8)
        zero_point = None

    return scale, zero_point, abs_max


def quantize_linear_weight(
    weight: torch.Tensor,
    *,
    bits: int = 8,
    symmetric: bool = True,
    per_channel: bool = False,
    channel_dim: int = 0,
) -> Dict[str, Any]:
    """Quantize a linear weight to INT8 symmetric (dequantize-on-load).

    Returns a dict with the quantized int8 tensor, scale, metadata and the
    byte size of the quantized storage (int8 weights + float32 scales).
    """
    if not symmetric:
        raise ValueError("only symmetric quantization supported")
    scale, zero_point, abs_max = _scale_zero_point(
        weight, bits=bits, symmetric=True,
        per_channel=per_channel, channel_dim=channel_dim,
    )
    qmin = -(2 ** (bits - 1))
    qmax = 2 ** (bits - 1) - 1

    q_weight = (weight / scale).round().clamp(qmin, qmax).to(torch.int8)
    dq_weight = q_weight.to(weight.dtype) * scale

    numel = weight.numel()
    scale_elems = scale.numel()
    quantized_bytes = numel * 1 + scale_elems * 4
    original_bytes = numel * 4  # float32

    return {
        "q_weight": q_weight,
        "scale": scale,
        "zero_point": zero_point,
        "abs_max": abs_max,
        "bits": bits,
        "symmetric": symmetric,
        "per_channel": per_channel,
        "channel_dim": channel_dim,
        "shape": list(weight.shape),
        "dtype": str(weight.dtype),
        "quantized_bytes": int(quantized_bytes),
        "original_bytes": int(original_bytes),
        "bytes_saved": int(original_bytes - quantized_bytes),
        "compression_ratio": float(original_bytes / max(1, quantized_bytes)),
    }


def dequantize_linear_weight(packed: Dict[str, Any]) -> torch.Tensor:
    """Reconstruct a float weight from a quantize_linear_weight dict."""
    q_weight = packed["q_weight"]
    scale = packed["scale"]
    return q_weight.to(torch.float32) * scale


class QuantizedLinear(nn.Module):
    """A Linear layer whose weight is stored INT8-quantized and dequantized on
    each forward.

    Wraps an nn.Linear: on construction the weight is quantized (per-tensor by
    default); forward dequantizes and uses F.linear so the math is identical to
    a full-precision linear except for quantization error. Bias stays full
    precision. Deterministic for the same input weight.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        *,
        bits: int = 8,
        per_channel: bool = False,
        channel_dim: int = 0,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.per_channel = per_channel
        self.channel_dim = channel_dim

        self.register_buffer("weight_fp", torch.empty(out_features, in_features))
        if bias:
            self.register_buffer("bias", torch.empty(out_features))
        else:
            self.register_buffer("bias", None)

        self._packed: Optional[Dict[str, Any]] = None

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        *,
        bits: int = 8,
        per_channel: bool = False,
        channel_dim: int = 0,
    ) -> "QuantizedLinear":
        ql = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            bits=bits,
            per_channel=per_channel,
            channel_dim=channel_dim,
        )
        with torch.no_grad():
            ql.weight_fp.copy_(linear.weight.detach())
            if linear.bias is not None:
                ql.bias.copy_(linear.bias.detach())
            packed = quantize_linear_weight(
                linear.weight.detach(),
                bits=bits,
                symmetric=True,
                per_channel=per_channel,
                channel_dim=channel_dim,
            )
        ql._packed = packed
        return ql

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._packed is None:
            raise RuntimeError("QuantizedLinear not initialized with weights")
        weight = dequantize_linear_weight(self._packed)
        return F.linear(x, weight, self.bias)

    def quantization_error(self) -> float:
        """Mean abs error between dequantized and full-precision weight."""
        if self._packed is None:
            raise RuntimeError("not initialized")
        dq = dequantize_linear_weight(self._packed)
        return float((dq - self.weight_fp).abs().mean().item())

    def stats(self) -> Dict[str, Any]:
        if self._packed is None:
            raise RuntimeError("not initialized")
        return {
            "original_bytes": self._packed["original_bytes"],
            "quantized_bytes": self._packed["quantized_bytes"],
            "bytes_saved": self._packed["bytes_saved"],
            "compression_ratio": self._packed["compression_ratio"],
            "bits": self._packed["bits"],
            "per_channel": self._packed["per_channel"],
        }
