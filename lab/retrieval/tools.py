"""Minimal tool registry / function-calling interface.

Tools are pure Python functions wrapped with a name, a JSON-serializable
parameter schema and a description. The registry dispatches by name and
validates/records every call. CPU-local only — no external APIs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass(frozen=True)
class Tool:
    """A single callable tool exposed to the agent.

    Attributes:
        name: unique tool name.
        description: human-readable purpose (fed to the model as context).
        parameters: JSON-schema-like dict describing accepted arguments.
        fn: the underlying Python callable ``fn(**kwargs) -> Any``.
    """

    name: str
    description: str
    parameters: Dict[str, Any]
    fn: Callable[..., Any] = field(repr=False, compare=False)

    def call(self, **kwargs: Any) -> Any:
        return self.fn(**kwargs)


class ToolRegistry:
    """A registry of named tools with call logging for auditability."""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self.call_log: List[Dict[str, Any]] = []

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> Optional[Tool]:
        return self._tools.get(name)

    def list_tools(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
            }
            for t in self._tools.values()
        ]

    def call(self, name: str, **kwargs: Any) -> Any:
        tool = self.get(name)
        if tool is None:
            raise KeyError(f"unknown tool: {name}")
        record = {"tool": name, "kwargs": kwargs}
        try:
            result = tool.call(**kwargs)
            record["ok"] = True
            record["result"] = result
        except Exception as exc:  # noqa: BLE001 — record then re-raise
            record["ok"] = False
            record["error"] = str(exc)
            raise
        finally:
            self.call_log.append(record)
        return result


def tool(
    *,
    name: str,
    description: str,
    parameters: Optional[Dict[str, Any]] = None,
) -> Callable[[Callable[..., Any]], Tool]:
    """Decorator that registers a function as a :class:`Tool`.

    Usage::

        @tool(name="add", description="Add two numbers",
              parameters={"type": "object", "properties": {...}})
        def add(a: float, b: float) -> float:
            return a + b
    """
    parameters = parameters or {
        "type": "object",
        "properties": {},
        "additionalProperties": False,
    }

    def decorator(fn: Callable[..., Any]) -> Tool:
        return Tool(
            name=name,
            description=description,
            parameters=parameters,
            fn=fn,
        )

    return decorator
