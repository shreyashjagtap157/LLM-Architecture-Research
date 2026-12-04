"""Bounded request-local editable slot memory (v10 section 7.4).

An explicit, bounded slot store owned by one live request or task.  Unlike a
recurrent state, slots have individually addressable identities and lifecycle
operations; unlike the KV cache, they are not retained merely because a token
was attended; the default lifetime is the current request.

This is an *experiment candidate*, not a production memory subsystem.  The
default profile keeps it disabled until overwrite, versioning, distractor,
no-write-signal, deletion, prompt-injection and open-text entity-resolution
tests pass.  All state is in-memory and synthetic — no network, no datasets,
no external services.

Contract (§7.4):
  * WRITE only when a write gate passes a calibrated threshold AND the source
    is admissible.
  * Conflicting versions are preserved with provenance (versioned, linked via
    ``supersedes``) rather than silently overwritten.
  * Protect critical records under explicit policy; allow authorized
    revocation/deletion (invalidate).
  * Sparse retrieval fallback when a query cannot be answered from slots with
    sufficient evidence.
  * Hard per-request slot and byte budget; every write/overwrite/eviction/
    fallback/retrieval cost is exposed.
  * One store per request: stores never share state, so there is no
    cross-request leakage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional


@dataclass(frozen=True)
class SlotRecord:
    """One versioned slot record.

    ``version`` increments on each write to the same key.  ``supersedes``
    references the previous version's key so conflicting versions are linked
    and never silently discarded.
    """

    key: str
    value: str
    identity: Optional[str] = None
    source_span: Optional[str] = None
    timestamp: float = 0.0
    version: int = 1
    confidence: float = 1.0
    protection: str = "none"  # "none" | "protected"
    expiry: Optional[float] = None  # absolute expiry timestamp, or None
    supersedes: Optional[str] = None  # key of the version this replaces


@dataclass
class SlotWriteResult:
    """Outcome of a write attempt."""

    status: str  # "written" | "overwritten" | "rejected_budget" | "rejected_gate" | "rejected_inadmissible"
    key: str
    version: int
    cost: float = 0.0
    reason: str = ""
    evicted_keys: List[str] = field(default_factory=list)


@dataclass
class SlotFallbackResult:
    """Outcome of a sparse-retrieval fallback."""

    hit: bool
    record: Optional[SlotRecord] = None
    cost: float = 0.0
    reason: str = ""


class SlotStore:
    """Bounded, versioned, request-local editable slot store.

    Args:
        request_id: stable id for the request/task that owns this store.
        max_slots: hard cap on the number of active keys.
        max_bytes: hard cap on the sum of active value bytes.
        clock: optional callable returning the current timestamp (float).
            Defaults to ``time.time``.  Injected so tests are deterministic.
        write_threshold: calibrated write-gate threshold in [0, 1].  A write
            succeeds only when ``write_gate_score >= write_threshold``.
        write_cost: fixed cost charged per write attempt.
        retrieval_cost: fixed cost charged per retrieval.
        fallback_cost: fixed cost charged per fallback attempt.
    """

    def __init__(
        self,
        request_id: str,
        *,
        max_slots: int = 64,
        max_bytes: int = 4096,
        clock: Optional[Callable[[], float]] = None,
        write_threshold: float = 0.5,
        write_cost: float = 1.0,
        retrieval_cost: float = 0.1,
        fallback_cost: float = 5.0,
    ) -> None:
        if not request_id or not isinstance(request_id, str):
            raise ValueError("request_id must be a non-empty string")
        if max_slots < 1:
            raise ValueError("max_slots must be >= 1")
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        if not 0.0 <= write_threshold <= 1.0:
            raise ValueError("write_threshold must be in [0, 1]")

        self.request_id = request_id
        self.max_slots = int(max_slots)
        self.max_bytes = int(max_bytes)
        self._clock = clock or time.time
        self.write_threshold = float(write_threshold)
        self.write_cost = float(write_cost)
        self.retrieval_cost = float(retrieval_cost)
        self.fallback_cost = float(fallback_cost)

        # key -> list of SlotRecord versions, newest first.
        self._versions: Dict[str, List[SlotRecord]] = {}
        # key -> newest active (non-expired, non-invalidated) record.
        self._active: Dict[str, SlotRecord] = {}
        # access order for LRU eviction (most recently used last).
        self._order: List[str] = []

        # Cost exposure.
        self.write_cost_total: float = 0.0
        self.retrieval_cost_total: float = 0.0
        self.fallback_cost_total: float = 0.0
        self.eviction_cost_total: float = 0.0
        self.overwrite_cost_total: float = 0.0

        # Counters.
        self.writes = 0
        self.overwrites = 0
        self.retrievals = 0
        self.invalidations = 0
        self.fallbacks = 0

    # -- helpers -----------------------------------------------------------

    def _now(self) -> float:
        return float(self._clock())

    def _value_bytes(self, value: str) -> int:
        return len(value.encode("utf-8"))

    def _active_bytes(self) -> int:
        return sum(self._value_bytes(r.value) for r in self._active.values())

    def _touch(self, key: str) -> None:
        if key in self._order:
            self._order.remove(key)
        self._order.append(key)

    def _expire_and_invalidate(self) -> List[str]:
        """Drop expired/invalidated records from the active index.  Returns
        the keys that became inactive (versions remain for provenance)."""
        now = self._now()
        cleared: List[str] = []
        for key in list(self._active):
            rec = self._active[key]
            if rec.expiry is not None and rec.expiry <= now:
                del self._active[key]
                if key in self._order:
                    self._order.remove(key)
                cleared.append(key)
        return cleared

    # -- public API --------------------------------------------------------

    def write(
        self,
        key: str,
        value: str,
        *,
        write_gate_score: float,
        source_admissible: bool,
        identity: Optional[str] = None,
        source_span: Optional[str] = None,
        confidence: Optional[float] = None,
        protection: str = "none",
        ttl: Optional[float] = None,
    ) -> SlotWriteResult:
        """Attempt to write ``key``.

        The write gate and admissibility are checked *before* any budget or
        state mutation, so a rejected write never changes state or spends
        budget.  When the key already holds a *different* value, a new version
        is created and linked to the previous via ``supersedes``; the previous
        version is preserved for provenance.  When the value is identical, the
        existing record is refreshed (timestamp/confidence) without adding a
        version.
        """
        # Gate + admissibility first (no state change on rejection).
        if not source_admissible:
            return SlotWriteResult(
                "rejected_inadmissible", key, 0,
                cost=self.write_cost,
                reason="source not admissible for write",
            )
        if write_gate_score < self.write_threshold:
            return SlotWriteResult(
                "rejected_gate", key, 0,
                cost=self.write_cost,
                reason=f"write gate score {write_gate_score:.3f} < threshold {self.write_threshold:.2f}",
            )

        # Gate and admissibility passed: count the write attempt and its cost.
        self.write_cost_total += self.write_cost

        expiry: Optional[float] = None
        if ttl is not None and ttl > 0:
            expiry = self._now() + float(ttl)
        conf = 1.0 if confidence is None else float(confidence)

        existing = self._active.get(key)
        same_value = existing is not None and existing.value == value

        if same_value:
            # Refresh the existing record in place (no new version).
            now = self._now()
            refreshed = SlotRecord(
                key=key,
                value=value,
                identity=identity if identity is not None else existing.identity,
                source_span=source_span if source_span is not None else existing.source_span,
                timestamp=now,
                version=existing.version,
                confidence=conf,
                protection=existing.protection,
                expiry=expiry if expiry is not None else existing.expiry,
                supersedes=existing.supersedes,
            )
            self._versions[key][0] = refreshed
            self._active[key] = refreshed
            self._touch(key)
            self.writes += 1
            return SlotWriteResult(
                "written", key, existing.version,
                cost=self.write_cost,
                reason="refreshed existing record (identical value)",
            )

        # New version.  Budget enforcement (evict LRU) before inserting a new
        # key so we never exceed the hard caps.
        new_version = 1 if existing is None else existing.version + 1
        record = SlotRecord(
            key=key,
            value=value,
            identity=identity,
            source_span=source_span,
            timestamp=self._now(),
            version=new_version,
            confidence=conf,
            protection=protection,
            expiry=expiry,
            supersedes=key if existing is not None else None,
        )

        if key not in self._active:
            # New key: enforce hard slot/byte budget via LRU eviction.
            evicted: List[str] = []
            while (
                len(self._active) >= self.max_slots
                or self._active_bytes() + self._value_bytes(value) > self.max_bytes
            ) and self._active:
                victim = self._order[0]
                self._evict(victim)
                evicted.append(victim)
                self.eviction_cost_total += 1.0
            # If a single value still exceeds the byte budget, reject.
            if self._value_bytes(value) > self.max_bytes:
                return SlotWriteResult(
                    "rejected_budget", key, 0,
                    cost=self.write_cost,
                    reason="single value exceeds byte budget",
                )

        # Insert / overwrite.
        self._versions.setdefault(key, []).insert(0, record)
        self._active[key] = record
        self._touch(key)

        if existing is not None:
            self.overwrites += 1
            self.overwrite_cost_total += 1.0
            status = "overwritten"
            reason = "new version created; previous version preserved (supersedes)"
        else:
            self.writes += 1
            status = "written"
            reason = "record written"

        return SlotWriteResult(
            status, key, new_version,
            cost=self.write_cost,
            reason=reason,
        )

    def _evict(self, key: str) -> None:
        if key in self._active:
            del self._active[key]
        if key in self._order:
            self._order.remove(key)

    def retrieve(self, key: str) -> Optional[SlotRecord]:
        """Return the newest active (non-expired, non-invalidated) record for
        ``key``, or ``None`` if absent/expired/invalidated."""
        self.retrieval_cost_total += self.retrieval_cost
        self.retrievals += 1
        self._expire_and_invalidate()
        rec = self._active.get(key)
        if rec is not None:
            self._touch(key)
        return rec

    def protect(self, key: str) -> bool:
        """Mark a record ``protected``.  Protected records can still be
        explicitly invalidated but are candidates for retention under policy."""
        self._expire_and_invalidate()
        rec = self._active.get(key)
        if rec is None:
            return False
        if rec.protection == "protected":
            return True
        updated = SlotRecord(
            key=rec.key,
            value=rec.value,
            identity=rec.identity,
            source_span=rec.source_span,
            timestamp=rec.timestamp,
            version=rec.version,
            confidence=rec.confidence,
            protection="protected",
            expiry=rec.expiry,
            supersedes=rec.supersedes,
        )
        self._versions[key][0] = updated
        self._active[key] = updated
        return True

    def invalidate(self, key: str, *, authorized: bool = True) -> bool:
        """Explicitly revoke/delete a record.  Requires authorization."""
        if not authorized:
            return False
        self._expire_and_invalidate()
        rec = self._active.pop(key, None)
        if rec is None:
            return False
        if key in self._order:
            self._order.remove(key)
        self.invalidations += 1
        return True

    def expire(self) -> List[str]:
        """Expire all records whose absolute expiry has passed.  Returns the
        keys that were expired."""
        return self._expire_and_invalidate()

    def fallback(self, query: str) -> SlotFallbackResult:
        """Sparse retrieval fallback.

        The slot store is an exact-key lookup; ``fallback`` is invoked when a
        query cannot be answered from slots with sufficient evidence.  This
        implementation records the fallback cost and reports a miss (a real
        system would route to a retriever/vector store here).  It never
        fabricates a match.
        """
        self.fallback_cost_total += self.fallback_cost
        self.fallbacks += 1
        return SlotFallbackResult(
            False,
            record=None,
            cost=self.fallback_cost,
            reason="no slot evidence for query; sparse retrieval fallback required",
        )

    def snapshot(self) -> Dict[str, object]:
        """Return a plain, JSON-friendly snapshot of the store (for audit)."""
        self._expire_and_invalidate()
        return {
            "request_id": self.request_id,
            "active_slots": len(self._active),
            "max_slots": self.max_slots,
            "active_bytes": self._active_bytes(),
            "max_bytes": self.max_bytes,
            "records": [
                {
                    "key": r.key,
                    "version": r.version,
                    "identity": r.identity,
                    "confidence": r.confidence,
                    "protection": r.protection,
                    "expiry": r.expiry,
                    "supersedes": r.supersedes,
                }
                for r in self._active.values()
            ],
            "costs": {
                "write": self.write_cost_total,
                "retrieval": self.retrieval_cost_total,
                "fallback": self.fallback_cost_total,
                "eviction": self.eviction_cost_total,
                "overwrite": self.overwrite_cost_total,
            },
            "counts": {
                "writes": self.writes,
                "overwrites": self.overwrites,
                "retrievals": self.retrievals,
                "invalidations": self.invalidations,
                "fallbacks": self.fallbacks,
            },
        }
