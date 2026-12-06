"""Model implementations for the laboratory.

Each model is a self-contained torch.nn.Module with property tests covering
causality, parameter matching against controls, state reset and determinism.
Models are dataset-independent: they operate on synthetic token ids.

``build_model`` is the model-construction mechanism (§5.3): it instantiates a
researched architectural configuration from a ``LabConfig`` model block, so an
SLM can be built from a versioned, hashed config rather than falling back to a
hand-wired dense baseline.
"""

from __future__ import annotations

from typing import Any

import torch

from lab.config import LabConfig

from .dense import DenseDecoder, GQADecoder, MLADecoder
from .hybrid_decoder import HybridDecoder


def build_model(config: LabConfig, vocab_size: int, seed: int = 0):
    """Instantiate the model described by ``config.model``.

    Supported ``config.model["family"]`` values:

    - ``"dense"``: dense decoder-only Transformer (MHA, the control baseline).
    - ``"gqa"``: grouped-query attention decoder (v10 section 4.5), with
      ``n_kv_head`` key/value heads shared across ``n_head`` query heads.
    - ``"mla"``: multi-head latent attention decoder (v10 section 4.5), which
      compresses key/value into a shared latent ``d_c`` per position for a
      smaller KV cache.
    - ``"hybrid"``: hybrid dense / linear-attention decoder with a static
      per-layer mixing schedule (§4).

    Extra keys in ``config.model`` are forwarded as constructor arguments where
    recognized; unknown keys are ignored here (the config schema itself is
    validated by ``LabConfig``).
    """
    model_cfg = dict(config.model or {})
    family = str(model_cfg.pop("family", "dense"))

    common = dict(
        vocab_size=vocab_size,
        block_size=int(model_cfg.pop("block_size", 128)),
        n_layer=int(model_cfg.pop("n_layer", 3)),
        n_head=int(model_cfg.pop("n_head", 4)),
        d_model=int(model_cfg.pop("d_model", 192)),
        dropout=float(model_cfg.pop("dropout", 0.0)),
    )
    torch.manual_seed(seed)
    if family == "dense":
        model = DenseDecoder(
            pos_encoding=str(model_cfg.pop("pos_encoding", "learned")),
            block_norm=str(model_cfg.pop("block_norm", "layer")),
            block_mlp=str(model_cfg.pop("block_mlp", "gelu")),
            **common,
        )
    elif family == "gqa":
        model = GQADecoder(
            n_kv_head=int(model_cfg.pop("n_kv_head", 1)),
            **common,
        )
    elif family == "mla":
        model = MLADecoder(
            d_c=model_cfg.pop("d_c", None),
            **common,
        )
    elif family == "hybrid":
        model = HybridDecoder(
            schedule=model_cfg.pop("schedule", None),
            interleave=bool(model_cfg.pop("interleave", False)),
            mixer=str(model_cfg.pop("mixer", "dense")),
            eps=float(model_cfg.pop("eps", 1e-6)),
            **common,
        )
    else:
        raise ValueError(f"unknown model family: {family!r}")
    return model


__all__ = ["DenseDecoder", "GQADecoder", "MLADecoder", "HybridDecoder", "build_model"]
