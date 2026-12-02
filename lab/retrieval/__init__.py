"""Retrieval, tool-use and agent primitives for the lab.

CPU-local, deterministic, synthetic-only. No network, no downloads, no global
installs. Provides:

* a minimal tool registry / function-calling interface;
* a synthetic document corpus and a deterministic retriever (term-frequency
  scoring over shingles, no embedding downloads);
* a small agent loop that can call tools (retrieve, calculator) to answer
  questions, with bounded step counts and full trace recording.

All inputs are synthetic — no real documents, no web search, no external APIs.
"""

from __future__ import annotations

from lab.retrieval.tools import Tool, ToolRegistry, tool
from lab.retrieval.retriever import SyntheticDocument, ShingleRetriever
from lab.retrieval.agent import Agent, AgentStep, run_agent

__all__ = [
    "Tool",
    "ToolRegistry",
    "tool",
    "SyntheticDocument",
    "ShingleRetriever",
    "Agent",
    "AgentStep",
    "run_agent",
]
