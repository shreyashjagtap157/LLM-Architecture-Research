"""Agent loop with tool use.

A tiny ReAct-style agent: given a question and a tool registry, it produces a
sequence of (thought, tool_call, observation) steps until it either answers or
hits the step bound. Fully deterministic for a fixed policy function — no model
downloads, no external API calls.

The policy is injected as a callable ``policy(question, history, available_tools)
-> action`` so tests can inject deterministic behavior. A default policy uses
the retriever tool then answers from retrieved evidence.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional

from lab.retrieval.tools import ToolRegistry


@dataclass(frozen=True)
class AgentStep:
    """One step of the agent loop."""

    step: int
    thought: str
    tool_name: Optional[str]
    tool_args: Optional[Dict[str, Any]]
    observation: Optional[str]
    answer: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "thought": self.thought,
            "tool_name": self.tool_name,
            "tool_args": self.tool_args,
            "observation": self.observation,
            "answer": self.answer,
        }


@dataclass
class Agent:
    """Deterministic tool-using agent with bounded steps and full trace.

    Attributes:
        registry: tool registry providing available tools.
        max_steps: maximum number of tool-calling steps before forced answer.
        steps: recorded step history.
        final_answer: the agent's final answer (set once the loop ends).
    """

    registry: ToolRegistry
    max_steps: int = 10
    steps: List[AgentStep] = field(default_factory=list)
    final_answer: Optional[str] = None

    @property
    def available_tools(self) -> List[Dict[str, Any]]:
        return self.registry.list_tools()

    def run(
        self,
        question: str,
        policy: Callable[[str, List[AgentStep], List[Dict[str, Any]]], Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Run the agent loop on ``question`` using ``policy`` to pick actions.

        ``policy`` receives (question, steps_so_far, available_tools) and must
        return a dict with either ``{"answer": "..."}`` to finish, or
        ``{"tool": name, "args": {...}}`` to call a tool.

        Returns a dict with ``steps``, ``final_answer`` and ``n_steps``.
        """
        self.steps = []
        self.final_answer = None

        for step_num in range(1, self.max_steps + 1):
            action = policy(question, list(self.steps), self.available_tools)

            answer = action.get("answer")
            if answer is not None:
                self.final_answer = str(answer)
                self.steps.append(
                    AgentStep(
                        step=step_num,
                        thought=action.get("thought", ""),
                        tool_name=None,
                        tool_args=None,
                        observation=None,
                        answer=self.final_answer,
                    )
                )
                return {
                    "steps": [s.to_dict() for s in self.steps],
                    "final_answer": self.final_answer,
                    "n_steps": len(self.steps),
                }

            tool_name = action.get("tool")
            tool_args = action.get("args", {}) or {}
            thought = action.get("thought", "")

            observation: Optional[str] = None
            try:
                result = self.registry.call(tool_name, **tool_args)
                observation = json.dumps(result, sort_keys=True) if not isinstance(result, str) else str(result)
            except Exception as exc:  # noqa: BLE001 — record observation and continue
                observation = f"ERROR: {exc}"

            self.steps.append(
                AgentStep(
                    step=step_num,
                    thought=thought,
                    tool_name=tool_name,
                    tool_args=dict(tool_args),
                    observation=observation,
                    answer=None,
                )
            )

        # Step bound reached without an answer.
        self.final_answer = (
            "unanswered: step bound reached (" f"{self.max_steps} steps)"
        )
        self.steps.append(
            AgentStep(
                step=self.max_steps + 1,
                thought="step bound reached; forced answer",
                tool_name=None,
                tool_args=None,
                observation=None,
                answer=self.final_answer,
            )
        )
        return {
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "n_steps": len(self.steps),
        }


def run_agent(
    question: str,
    registry: ToolRegistry,
    *,
    policy: Optional[Callable[..., Dict[str, Any]]] = None,
    max_steps: int = 10,
) -> Dict[str, Any]:
    """Convenience: build an Agent and run it with the given policy.

    Default policy: call the ``retrieve`` tool once with the question, then
    answer with the top retrieved document title and content snippet.
    """
    agent = Agent(registry=registry, max_steps=max_steps)

    if policy is None:
        def default_policy(q, steps, tools):
            if not steps:
                return {"thought": "retrieve relevant documents", "tool": "retrieve", "args": {"query": q}}
            # After one retrieval, answer from the observation.
            last_obs = steps[-1].observation or ""
            return {
                "thought": "answer from retrieved evidence",
                "answer": f"Based on retrieved evidence: {last_obs[:200]}",
            }

        policy = default_policy

    return agent.run(question, policy)
