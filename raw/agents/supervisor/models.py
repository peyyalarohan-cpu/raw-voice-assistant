"""
RAW Planner data model — the structured output of Planner.plan().

A Plan is produced once per user command, before any tool call is made. The
AgentLoop then drives Claude's tool-use turn by turn against the plan's intent
(the per-step `tool` hint is advisory context for the model, not a hard
dispatch table — Claude still chooses which registered tool to call each
iteration).
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Step:
    """One anticipated step of a Plan."""

    description: str
    tool: str | None = None
    completed: bool = False
    observation: str | None = None


@dataclass
class Plan:
    """Structured task plan produced by the Planner for one user command."""

    intent: str
    steps: list[Step] = field(default_factory=list)
    needs_clarification: bool = False
    clarification_question: str | None = None
    requires_browser: bool = False
    requires_network: bool = False
