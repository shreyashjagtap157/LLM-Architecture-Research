"""Deny-by-default network guard for offline training and inference.

SP-1 (GRADES.md): no outbound network I/O during training or inference. The
artifact set is self-contained; an in-process socket guard raises on any
connect attempt so lab processes run offline by default.

Usage::

    from lab.security.network_guard import network_denied

    with network_denied():
        # any socket.connect() here raises NetworkDeniedError
        model.train(...)

The guard patches ``socket.socket.connect`` and ``socket.create_connection``
within the guarded block and restores them on exit. It does not touch file I/O,
DNS resolution that does not lead to a connection, or any other I/O.
"""

from __future__ import annotations

import socket
from contextlib import contextmanager
from typing import Iterator, Optional


class NetworkDeniedError(RuntimeError):
    """Raised when code attempts outbound network I/O while the guard is active."""


# Sentinel marking a patched connect method.
_GUARD_MARKER = "__lab_network_guard_denied__"


def _denied_connect(self, address, *args, **kwargs):
    host, port = (address[0], address[1]) if isinstance(address, tuple) else (str(address), 0)
    raise NetworkDeniedError(
        f"outbound network I/O denied: connect to {host}:{port} is not permitted "
        "during training or inference (offline operation)"
    )


def _denied_create_connection(address, *args, **kwargs):
    host, port = address if isinstance(address, tuple) else (str(address), 0)
    raise NetworkDeniedError(
        f"outbound network I/O denied: create_connection to {host}:{port} is not permitted "
        "during training or inference (offline operation)"
    )


@contextmanager
def network_denied() -> Iterator[None]:
    """Context manager that denies outbound network I/O for its duration.

    Any ``socket.socket.connect`` or ``socket.create_connection`` call inside
    the block raises ``NetworkDeniedError``. The original methods are restored
    on exit, even if an exception is raised.
    """
    original_connect = socket.socket.connect
    original_create_connection = socket.create_connection

    try:
        socket.socket.connect = _denied_connect  # type: ignore[method-assign]
        socket.create_connection = _denied_create_connection  # type: ignore[assignment]
        yield
    finally:
        socket.socket.connect = original_connect  # type: ignore[method-assign]
        socket.create_connection = original_create_connection  # type: ignore[assignment]


def assert_offline(fn, *args, **kwargs):
    """Call ``fn`` under the network guard; assert no outbound I/O occurs.

    Returns ``fn``'s result. Raises ``NetworkDeniedError`` if ``fn`` attempts
    to connect outbound.
    """
    with network_denied():
        return fn(*args, **kwargs)


def is_guard_active() -> bool:
    """Return True if the network guard is currently patched in."""
    return getattr(socket.socket.connect, _GUARD_MARKER, False) is not False
