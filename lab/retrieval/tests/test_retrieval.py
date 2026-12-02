"""Tests for lab/retrieval: tools, retriever and agent.

All tests are synthetic, CPU-local and deterministic — no downloads, no
network, no external APIs.
"""

from __future__ import annotations

from lab.retrieval.agent import Agent, AgentStep, run_agent
from lab.retrieval.retriever import ShingleRetriever, SyntheticDocument, make_synthetic_corpus
from lab.retrieval.tools import Tool, ToolRegistry, tool


# -- tools -------------------------------------------------------------------

def test_tool_registry_register_and_call():
    registry = ToolRegistry()

    @tool(
        name="add",
        description="Add two numbers",
        parameters={
            "type": "object",
            "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
            "required": ["a", "b"],
        },
    )
    def add(a: float, b: float) -> float:
        return a + b

    registry.register(add)
    assert registry.get("add") is not None
    assert registry.get("nonexistent") is None
    assert registry.call("add", a=2, b=3) == 5
    assert len(registry.call_log) == 1
    assert registry.call_log[0]["tool"] == "add"
    assert registry.call_log[0]["ok"] is True
    assert registry.call_log[0]["result"] == 5


def test_tool_registry_unknown_tool_raises():
    registry = ToolRegistry()
    try:
        registry.call("no_such_tool")
    except KeyError:
        pass
    else:
        raise AssertionError("unknown tool must raise KeyError")


def test_tool_registry_duplicate_registration_raises():
    registry = ToolRegistry()

    @tool(name="dup", description="x", parameters={})
    def dup() -> int:
        return 1

    registry.register(dup)
    try:
        registry.register(dup)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate registration must raise ValueError")


def test_tool_registry_list_tools():
    registry = ToolRegistry()

    @tool(name="t1", description="first", parameters={"type": "object", "properties": {}})
    def t1() -> str:
        return "a"

    @tool(name="t2", description="second", parameters={"type": "object", "properties": {}})
    def t2() -> str:
        return "b"

    registry.register(t1)
    registry.register(t2)
    names = {t["name"] for t in registry.list_tools()}
    assert names == {"t1", "t2"}
    assert all("description" in t and "parameters" in t for t in registry.list_tools())


# -- retriever ---------------------------------------------------------------

def test_retriever_returns_relevant_doc():
    # A doc with known unique content should be retrieved for a matching query.
    docs = [
        SyntheticDocument(doc_id="d0", title="alpha", content="the quick brown fox jumps over the lazy dog"),
        SyntheticDocument(doc_id="d1", title="beta", content="quantum computing uses qubits and entanglement"),
        SyntheticDocument(doc_id="d2", title="gamma", content="distributed systems need consensus and replication"),
    ]
    retriever = ShingleRetriever(docs=docs)
    results = retriever.retrieve("the quick brown fox", top_k=3)
    assert len(results) == 1  # only the fox doc shares query shingles
    assert results[0][1] == 1.0  # perfect shingle overlap
    top_doc, top_score = results[0]
    assert top_doc.doc_id == "d0"


def test_retriever_deterministic():
    docs = make_synthetic_corpus(seed=1, n_docs=20)
    a = ShingleRetriever(docs=docs)
    b = ShingleRetriever(docs=docs)
    ra = a.retrieve("distributed systems consensus", top_k=5)
    rb = b.retrieve("distributed systems consensus", top_k=5)
    assert ra == rb


def test_retriever_empty_query_returns_none():
    docs = make_synthetic_corpus(seed=0, n_docs=5)
    retriever = ShingleRetriever(docs=docs)
    assert retriever.retrieve("", top_k=5) == []


def test_retriever_duplicate_doc_id_raises():
    d1 = SyntheticDocument(doc_id="d1", title="t1", content="hello world")
    d2 = SyntheticDocument(doc_id="d1", title="t2", content="goodbye world")
    try:
        ShingleRetriever(docs=[d1, d2])
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate doc_id must raise ValueError")


def test_document_fingerprint_stable():
    d = SyntheticDocument(doc_id="d1", title="title", content="content here")
    assert d.fingerprint == d.fingerprint
    assert len(d.fingerprint) == 64


# -- agent -------------------------------------------------------------------

def _build_registry_with_retrieve() -> ToolRegistry:
    docs = make_synthetic_corpus(seed=3, n_docs=10)
    retriever = ShingleRetriever(docs=docs)

    @tool(
        name="retrieve",
        description="Retrieve documents relevant to a query",
        parameters={
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    )
    def retrieve(query: str) -> str:
        results = retriever.retrieve(query, top_k=3)
        return "; ".join(f"{d.doc_id}:{d.title}" for d, _ in results)

    registry = ToolRegistry()
    registry.register(retrieve)
    return registry


def test_agent_runs_and_answers():
    registry = _build_registry_with_retrieve()

    def policy(question, steps, tools):
        if not steps:
            return {"thought": "retrieve", "tool": "retrieve", "args": {"query": question}}
        return {"thought": "answer", "answer": "final answer from evidence"}

    result = run_agent("quantum computing", registry, policy=policy, max_steps=5)
    assert result["final_answer"] == "final answer from evidence"
    assert result["n_steps"] == 2  # retrieve + answer
    assert len(result["steps"]) == 2


def test_agent_honors_step_bound():
    registry = _build_registry_with_retrieve()

    # Policy never answers, always calls retrieve.
    def policy(question, steps, tools):
        return {"thought": "keep retrieving", "tool": "retrieve", "args": {"query": question}}

    result = run_agent("quantum computing", registry, policy=policy, max_steps=2)
    assert result["final_answer"].startswith("unanswered: step bound reached")
    assert result["n_steps"] == 3  # 2 retrieve steps + 1 forced-answer step


def test_agent_tool_error_recorded():
    registry = ToolRegistry()

    @tool(name="fail", description="fails", parameters={"type": "object", "properties": {}})
    def fail() -> int:
        raise RuntimeError("boom")

    registry.register(fail)

    def policy(question, steps, tools):
        if not steps:
            return {"thought": "call failing tool", "tool": "fail", "args": {}}
        return {"thought": "answer", "answer": "done"}

    result = run_agent("q", registry, policy=policy, max_steps=5)
    assert result["n_steps"] == 2
    assert result["steps"][0]["observation"] is not None
    assert "ERROR: boom" in result["steps"][0]["observation"]


def test_agent_deterministic():
    registry = _build_registry_with_retrieve()

    def policy(question, steps, tools):
        if not steps:
            return {"thought": "retrieve", "tool": "retrieve", "args": {"query": question}}
        return {"thought": "answer", "answer": "deterministic answer"}

    a = run_agent("quantum computing", registry, policy=policy, max_steps=5)
    b = run_agent("quantum computing", registry, policy=policy, max_steps=5)
    assert a == b
