"""Bounded request-local editable slot memory (v10 section 7.4).

An experiment candidate: a per-request versioned slot store with an explicit
write gate, lifecycle operations (write/update/protect/invalidate/expire/
retrieve/fallback), hard slot/byte budgets, and exposed costs.  Not a
production memory subsystem — disabled by default until its lifecycle tests
pass (overwrite, versioning, distractor, no-write-signal, deletion,
prompt-injection, open-text entity resolution).
"""

from __future__ import annotations

from .slots import SlotFallbackResult, SlotRecord, SlotStore, SlotWriteResult

__all__ = ["SlotRecord", "SlotWriteResult", "SlotFallbackResult", "SlotStore"]
