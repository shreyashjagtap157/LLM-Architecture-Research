"""Property tests for lab/memory/slots.py: bounded request-local editable
slot memory (v10 section 7.4).

All tests are synthetic, deterministic and use an injected clock — no network,
no datasets, no external services.  The slot store is an experiment candidate;
these tests validate its lifecycle contract, not production readiness.
"""

from __future__ import annotations

from lab.memory.slots import (
    SlotFallbackResult,
    SlotRecord,
    SlotStore,
    SlotWriteResult,
)


def _clock_factory() -> list[float]:
    """Return a mutable clock and an advance helper."""
    now = [0.0]

    def advance(delta: float = 1.0) -> float:
        now[0] += delta
        return now[0]

    return now, advance


def test_write_succeeds_when_gate_and_admissible():
    now, advance = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    result = store.write(
        "k1", "v1",
        write_gate_score=0.9,
        source_admissible=True,
        identity="id-1",
        source_span="span-1",
        confidence=0.8,
    )
    assert isinstance(result, SlotWriteResult)
    assert result.status == "written"
    assert result.key == "k1"
    assert result.version == 1
    rec = store.retrieve("k1")
    assert rec is not None
    assert rec.value == "v1"
    assert rec.identity == "id-1"
    assert rec.source_span == "span-1"
    assert rec.confidence == 0.8


def test_write_rejected_below_gate_threshold():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0], write_threshold=0.5)
    result = store.write(
        "k1", "v1",
        write_gate_score=0.4,
        source_admissible=True,
    )
    assert result.status == "rejected_gate"
    assert result.version == 0
    assert store.retrieve("k1") is None
    # A rejected write is a true no-op: no state or cost change.
    assert store.write_cost_total == 0


def test_write_rejected_inadmissible_source():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    result = store.write(
        "k1", "v1",
        write_gate_score=0.9,
        source_admissible=False,
    )
    assert result.status == "rejected_inadmissible"
    assert store.retrieve("k1") is None


def test_identical_value_refreshes_without_new_version():
    now, advance = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    r1 = store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    advance(5.0)
    r2 = store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    assert r1.status == "written"
    assert r2.status == "written"
    assert r1.version == 1
    assert r2.version == 1  # no new version for identical value
    assert len(store._versions["k1"]) == 1


def test_different_value_creates_version_and_preserves_previous():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    result = store.write("k1", "v2", write_gate_score=0.9, source_admissible=True)
    assert result.status == "overwritten"
    assert result.version == 2
    # Retrieve returns the newest version.
    rec = store.retrieve("k1")
    assert rec is not None
    assert rec.value == "v2"
    assert rec.version == 2
    # Previous version preserved (versioned, linked via supersedes).
    versions = store._versions["k1"]
    assert len(versions) == 2
    assert versions[0].value == "v2"
    assert versions[1].value == "v1"
    assert versions[0].supersedes == "k1"
    assert versions[1].supersedes is None


def test_retrieve_returns_none_for_unknown_key():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    assert store.retrieve("missing") is None


def test_expired_record_not_returned():
    now, advance = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True, ttl=2.0)
    assert store.retrieve("k1") is not None
    advance(3.0)  # past expiry
    assert store.retrieve("k1") is None


def test_invalidate_removes_record():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    assert store.retrieve("k1") is not None
    assert store.invalidate("k1", authorized=True) is True
    assert store.retrieve("k1") is None
    assert store.invalidations == 1


def test_invalidate_requires_authorization():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    assert store.invalidate("k1", authorized=False) is False
    assert store.retrieve("k1") is not None
    assert store.invalidations == 0


def test_protect_marks_record():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True, protection="none")
    assert store.protect("k1") is True
    rec = store.retrieve("k1")
    assert rec is not None
    assert rec.protection == "protected"
    assert store.protect("missing") is False


def test_hard_slot_budget_evicts_lru():
    now, advance = _clock_factory()
    store = SlotStore("req-1", max_slots=2, max_bytes=10000, clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    advance(1.0)
    store.write("k2", "v2", write_gate_score=0.9, source_admissible=True)
    advance(1.0)
    store.write("k3", "v3", write_gate_score=0.9, source_admissible=True)
    # k1 (LRU) should have been evicted to make room for k3.
    assert store.retrieve("k1") is None
    assert store.retrieve("k2") is not None
    assert store.retrieve("k3") is not None
    assert len(store._active) == 2
    assert store.eviction_cost_total > 0


def test_hard_byte_budget_single_value_too_large_rejected():
    """A single value larger than the byte budget can never be written,
    even after evicting everything."""
    now, _ = _clock_factory()
    store = SlotStore("req-1", max_slots=10, max_bytes=3, clock=lambda: now[0])
    result = store.write("k1", "abcdef", write_gate_score=0.9, source_admissible=True)  # 6 bytes > 3
    assert result.status == "rejected_budget"
    assert store.retrieve("k1") is None
    assert store.eviction_cost_total == 0


def test_hard_byte_budget_evicts_lru_then_writes():
    now, _ = _clock_factory()
    store = SlotStore("req-1", max_slots=10, max_bytes=5, clock=lambda: now[0])
    r1 = store.write("k1", "hi", write_gate_score=0.9, source_admissible=True)  # 2 bytes
    assert r1.status == "written"
    # k2 (5 bytes) would exceed budget with k1 present (2+5=7 > 5): evict k1, then write k2.
    r2 = store.write("k2", "hello", write_gate_score=0.9, source_admissible=True)  # 5 bytes
    assert r2.status == "written"
    assert store.retrieve("k1") is None
    assert store.retrieve("k2") is not None
    assert store.retrieve("k2").value == "hello"
    assert store.eviction_cost_total > 0


def test_rejected_write_changes_no_state():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    before = store.snapshot()
    store.write("k1", "v1", write_gate_score=0.1, source_admissible=True)  # rejected gate
    after = store.snapshot()
    assert before == after
    assert store.retrieve("k1") is None


def test_costs_exposed():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    store.retrieve("k1")
    store.fallback("q")
    snap = store.snapshot()
    assert isinstance(snap, dict)
    assert snap["costs"]["write"] > 0
    assert snap["costs"]["retrieval"] > 0
    assert snap["costs"]["fallback"] > 0
    assert snap["counts"]["writes"] >= 1
    assert snap["counts"]["retrievals"] >= 1
    assert snap["counts"]["fallbacks"] == 1


def test_fallback_reports_miss_and_cost():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    result = store.fallback("unknown query")
    assert isinstance(result, SlotFallbackResult)
    assert result.hit is False
    assert result.record is None
    assert result.cost > 0
    assert store.fallbacks == 1


def test_cross_request_isolation():
    now, _ = _clock_factory()
    a = SlotStore("req-a", clock=lambda: now[0])
    b = SlotStore("req-b", clock=lambda: now[0])
    a.write("k1", "value-a", write_gate_score=0.9, source_admissible=True)
    b.write("k1", "value-b", write_gate_score=0.9, source_admissible=True)
    assert a.retrieve("k1").value == "value-a"
    assert b.retrieve("k1").value == "value-b"
    assert a.request_id != b.request_id


def test_snapshot_is_json_friendly():
    import json

    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True, identity="id-1")
    payload = json.dumps(store.snapshot())
    assert "req-1" in payload
    assert "k1" in payload


def test_default_protection_is_none():
    now, _ = _clock_factory()
    store = SlotStore("req-1", clock=lambda: now[0])
    store.write("k1", "v1", write_gate_score=0.9, source_admissible=True)
    rec = store.retrieve("k1")
    assert rec is not None
    assert rec.protection == "none"
