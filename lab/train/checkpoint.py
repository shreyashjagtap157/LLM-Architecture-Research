"""Checkpoint save/load with SHA-256 integrity verification.

Saves model weights alongside a SHA-256 sidecar manifest. Loading verifies
the payload hash against the manifest before applying weights; a bit-flip or
truncation raises instead of silently loading corrupt state. Falls back to
the last verified checkpoint when one is supplied.

All inputs are synthetic token ids and weights — no real corpora or datasets
are materialized here.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from lab.train.run import payload_sha256


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    step: int,
    val_loss: float,
    config_sha256: str = "",
) -> str:
    """Save model weights with a SHA-256 sidecar manifest.

    Writes two files next to ``path``:

    - ``path`` itself: the state dict (PyTorch binary).
    - ``path + ".sha256``: JSON manifest with the payload hash, step,
      val_loss and config_sha256.

    Returns the payload SHA-256 hex digest.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)

    state = model.state_dict()
    weights_hash = payload_sha256(state)

    manifest: Dict[str, Any] = {
        "step": int(step),
        "val_loss": float(val_loss),
        "config_sha256": str(config_sha256),
        "weights_sha256": weights_hash,
    }

    torch.save(state, destination)
    manifest_path = destination.with_suffix(destination.suffix + ".sha256")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return weights_hash


def _load_manifest(path: Path) -> Dict[str, Any]:
    manifest_path = path.with_suffix(path.suffix + ".sha256")
    if not manifest_path.exists():
        raise FileNotFoundError(f"no SHA-256 manifest for checkpoint {path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def _verify_payload(path: Path, expected_hash: str) -> Dict[str, torch.Tensor]:
    """Load and verify the checkpoint payload hash; raise on mismatch."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    actual_hash = payload_sha256(state)
    if actual_hash != expected_hash:
        raise ValueError(
            "checkpoint payload hash mismatch: expected "
            f"{expected_hash}, got {actual_hash}; refusing to load corrupt weights"
        )
    return state


def load_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    fallback: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load model weights from a checkpoint, verifying SHA-256 first.

    Verifies the payload hash against the sidecar manifest before applying
    weights. Raises ``ValueError`` on hash mismatch (corrupt or truncated
    weights). If ``fallback`` is provided and loading from ``path`` fails,
    attempts to load from the fallback checkpoint instead. Returns the manifest
    dict from the successfully loaded checkpoint.
    """
    destination = Path(path)
    last_error: Optional[Exception] = None

    try:
        manifest = _load_manifest(destination)
    except FileNotFoundError:
        # No sidecar manifest: propagate directly so callers can distinguish
        # "no manifest" from "corrupt payload".
        raise
    expected_hash = str(manifest["weights_sha256"])
    try:
        state = _verify_payload(destination, expected_hash)
    except Exception as exc:  # noqa: BLE001 — corrupt payload triggers fallback
        last_error = exc
    else:
        model.load_state_dict(state)
        return manifest

    if fallback is not None:
        fallback_path = Path(fallback)
        try:
            manifest = _load_manifest(fallback_path)
        except FileNotFoundError:
            raise
        expected_hash = str(manifest["weights_sha256"])
        try:
            state = _verify_payload(fallback_path, expected_hash)
        except Exception as fallback_exc:  # noqa: BLE001
            raise ValueError(
                f"failed to load checkpoint {destination}: {last_error}; "
                f"fallback {fallback_path} also failed: {fallback_exc}"
            ) from fallback_exc
        model.load_state_dict(state)
        return manifest

    raise ValueError(f"failed to load checkpoint {destination}: {last_error}") from last_error
