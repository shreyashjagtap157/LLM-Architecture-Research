"""SP-1: offline operation — no outbound network I/O during training or inference.

The socket guard raises NetworkDeniedError on any connect attempt inside the
guarded block, and restores the original socket methods on exit.
"""

from __future__ import annotations

import socket
from pathlib import Path

import pytest

from lab.security.network_guard import NetworkDeniedError, assert_offline, network_denied


def test_connect_raises_under_guard():
    with network_denied():
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        with pytest.raises(NetworkDeniedError):
            sock.connect(("example.com", 443))
        sock.close()


def test_create_connection_raises_under_guard():
    with network_denied():
        with pytest.raises(NetworkDeniedError):
            socket.create_connection(("example.com", 443), timeout=1)


def test_guard_restores_socket_after_exit():
    with network_denied():
        pass
    # After exit, socket methods should be restored (no exception means the
    # original connect is callable; we just verify no permanent patch remains).
    assert not getattr(socket.socket.connect, "__lab_network_guard_denied__", False)


def test_assert_offline_allows_offline_call():
    result = assert_offline(lambda: 42)
    assert result == 42


def test_assert_offline_denies_network_call():
    def try_connect():
        socket.create_connection(("example.com", 80), timeout=1)

    with pytest.raises(NetworkDeniedError):
        assert_offline(try_connect)


def test_model_training_offline(tmp_path):
    """A training-like call completes under the guard without touching the network."""
    from lab.config import LabConfig
    from lab.data.synthetic import repeating_pattern_corpus
    from lab.models.dense import DenseDecoder
    from lab.train.run import train_run

    corpus = repeating_pattern_corpus(seed=1, length=500, block="ab")
    config = LabConfig(
        name="offline-smoke",
        seed=0,
        model={"family": "dense", "block_size": 8, "n_layer": 1, "n_head": 2, "d_model": 16},
        training={"batch_size": 4, "max_steps": 4, "log_every": 1, "eval_batches": 1, "lr": 0.01, "weight_decay": 0.0, "grad_clip": 1.0},
        data={"kind": "repeating_pattern", "length": 500},
    )
    import torch

    torch.manual_seed(0)
    model = DenseDecoder(vocab_size=corpus.vocab_size, block_size=8, n_layer=1, n_head=2, d_model=16)

    record = assert_offline(
        train_run, config, model, corpus, seed=3, output=tmp_path / "offline_run.json"
    )
    assert record["weights_sha256"] and len(record["weights_sha256"]) == 64
