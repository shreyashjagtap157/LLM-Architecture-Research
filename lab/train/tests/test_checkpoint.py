"""Checkpoint save/load with SHA-256 integrity verification tests.

All tests use synthetic in-memory models — no datasets are downloaded or
materialized. Covers SP-5: corrupt or truncated weights are detected and
refused, never silently used.
"""

from __future__ import annotations

import json
import struct

import torch

from lab.models.dense import DenseDecoder
from lab.train.checkpoint import load_checkpoint, save_checkpoint


def _build_model(seed: int = 0) -> DenseDecoder:
    torch.manual_seed(seed)
    return DenseDecoder(
        vocab_size=16, block_size=8, n_layer=1, n_head=2, d_model=16,
        dropout=0.0,
    ).eval()


def test_save_and_load_round_trip(tmp_path):
    model = _build_model(seed=7)
    path = tmp_path / "ckpt.pt"
    weights_hash = save_checkpoint(
        model, path, step=100, val_loss=2.5, config_sha256="abc",
    )
    assert len(weights_hash) == 64

    # Fresh model with different weights.
    loaded = _build_model(seed=99)
    manifest = load_checkpoint(loaded, path)

    assert manifest["step"] == 100
    assert manifest["val_loss"] == 2.5
    assert manifest["weights_sha256"] == weights_hash
    # Weights should match the saved model exactly.
    for key in model.state_dict():
        assert torch.equal(
            model.state_dict()[key], loaded.state_dict()[key]
        ), f"weights differ at {key}"


def test_bit_flip_raises(tmp_path):
    model = _build_model(seed=3)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(model, path, step=50, val_loss=1.5)

    # Corrupt the payload by flipping a byte deep in the tensor data region.
    payload = path.read_bytes()
    corrupted = bytearray(payload)
    corrupted[-50] ^= 0xFF
    path.write_bytes(bytes(corrupted))

    loaded = _build_model(seed=99)
    try:
        load_checkpoint(loaded, path)
    except ValueError:
        pass
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("load_checkpoint accepted a corrupted payload")


def test_fallback_to_previous_checkpoint(tmp_path):
    good = _build_model(seed=11)
    bad = _build_model(seed=99)

    good_path = tmp_path / "ckpt_good.pt"
    bad_path = tmp_path / "ckpt_bad.pt"

    save_checkpoint(good, good_path, step=10, val_loss=0.5)
    save_checkpoint(bad, bad_path, step=20, val_loss=0.3)

    # Corrupt the primary checkpoint (deep in tensor data).
    payload = bad_path.read_bytes()
    corrupted = bytearray(payload)
    corrupted[-50] ^= 0xFF
    bad_path.write_bytes(bytes(corrupted))

    # Loading from the corrupt checkpoint should fall back to the good one.
    loaded = _build_model(seed=0)
    manifest = load_checkpoint(loaded, bad_path, fallback=good_path)
    assert manifest["step"] == 10
    assert manifest["val_loss"] == 0.5


def test_fallback_also_corrupt_raises(tmp_path):
    bad = _build_model(seed=5)
    path = tmp_path / "ckpt.pt"
    fallback = tmp_path / "fallback.pt"

    save_checkpoint(bad, path, step=1, val_loss=0.1)
    save_checkpoint(bad, fallback, step=2, val_loss=0.2)

    # Corrupt both (deep in tensor data).
    for p in (path, fallback):
        payload = p.read_bytes()
        corrupted = bytearray(payload)
        corrupted[-50] ^= 0xFF
        p.write_bytes(bytes(corrupted))

    loaded = _build_model(seed=0)
    try:
        load_checkpoint(loaded, path, fallback=fallback)
    except ValueError:
        pass
    else:
        raise AssertionError("load_checkpoint accepted when both primary and fallback are corrupt")


def test_missing_manifest_raises(tmp_path):
    model = _build_model(seed=1)
    path = tmp_path / "ckpt.pt"
    # Write only the .pt file, no .sha256 manifest.
    torch.save(model.state_dict(), path)

    loaded = _build_model(seed=0)
    try:
        load_checkpoint(loaded, path)
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("load_checkpoint accepted a checkpoint without a manifest")
