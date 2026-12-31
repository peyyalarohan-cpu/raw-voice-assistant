"""
RAW Planner — turns one user command into a structured Plan before any tool
call is made.

The planner runs as a single forced tool call (tool_choice pins the model to
emit_plan) rather than asking Claude to free-write JSON — forcing the call
guarantees a schema-valid structured result instead of requiring us to parse
prose. AgentLoop then drives the actual tool-use turns against the Plan's
intent; the plan's `steps` are advisory context for the model and for the UI
progress display, not a hard dispatch table AgentLoop enforces.
"""
from __future__ import annotations

from typing import Any

from raw.agents.claude_adapter.claude_adapter import ClaudeAdapter
from raw.agents.supervisor.models import Plan, Step

PLANNER_TOOL_NAME = "emit_plan"

PLANNER_SYSTEM_PROMPT = """You are RAW's task planner.

Read the user's request and call emit_plan exactly once with:
- intent: a concise restatement of what they want accomplished.
- steps: an ordered list of anticipated steps, each with a short description
  and (if known) which kind of tool it will likely use (e.g. "browser",
  "filesystem", "git", "workspace").
- needs_clarification + clarification_question: set needs_clarification true
  and ask ONE specific question ONLY if the request is genuinely ambiguous or
  missing information required to proceed (e.g. "change my wallpaper" without
  saying which style). Do not ask about things you can reasonably infer or
  that a sensible default handles.
- requires_browser / requires_network: true if any step needs internet access
  or a web browser. Any request to search, look up, or find information on
  the web (even if you already know a plausible answer from training data)
  requires a browser step — set requires_browser/requires_network true and
  include a step that uses the "browser" tool. Do not plan to answer such a
  request from your own knowledge instead of actually searching.

Do not perform the task yourself — only plan it."""

PLANNER_TOOL_SCHEMA: dict[str, Any] = {
    "name": PLANNER_TOOL_NAME,
    "description": "Emit a structured execution plan for the user's request.",
    "input_schema": {
        "type": "object",
        "properties": {
            "intent": {
                "type": "string",
                "description": "Concise restatement of what the user wants accomplished.",
            },
            "steps": {
                "type": "array",
                "description": "Ordered anticipated steps to accomplish the intent.",
                "items": {
                    "type": "object",
                    "properties": {
                        "description": {"type": "string"},
                        "tool": {
                            "type": "string",
                            "description": "Kind of tool this step will likely use, if known.",
                        },
                    },
                    "required": ["description"],
                },
            },
            "needs_clarification": {"type": "boolean"},
            "clarification_question": {"type": "string"},
            "requires_browser": {"type": "boolean"},
            "requires_network": {"type": "boolean"},
        },
        "required": ["intent"],
    },
}


class Planner:
    """Produces one Plan per user command via a single forced tool call."""

    def __init__(self, claude_adapter: ClaudeAdapter) -> None:
        self._claude = claude_adapter

    async def plan(self, command: str, history: list[dict[str, Any]] | None = None) -> Plan:
        messages = list(history or []) + [{"role": "user", "content": command}]

        turn = await self._claude.stream_with_tools(
            messages=messages,
            tools=[PLANNER_TOOL_SCHEMA],
            tool_choice={"type": "tool", "name": PLANNER_TOOL_NAME},
            system=PLANNER_SYSTEM_PROMPT,
            caller="planner",
        )

        if not turn.tool_uses:
            # Forced tool_choice should always produce a tool call, but a
            # planning failure must degrade to "no plan" rather than crash
            # the conversation — AgentLoop can still attempt the raw command.
            return Plan(intent=command, steps=[])

        data = turn.tool_uses[0].input
        steps = [
            Step(description=s["description"], tool=s.get("tool"))
            for s in data.get("steps", [])
        ]
        return Plan(
            intent=data.get("intent", command),
            steps=steps,
            needs_clarification=data.get("needs_clarification", False),
            clarification_question=data.get("clarification_question"),
            requires_browser=data.get("requires_browser", False),
            requires_network=data.get("requires_network", False),
        )
