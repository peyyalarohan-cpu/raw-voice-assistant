"""
RAW Conversation Context — tracks multi-turn state within a session.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

from raw.agents.supervisor.models import Plan


@dataclass
class Turn:
    role: str  # "user" | "assistant"
    content: str
    timestamp: datetime = field(default_factory=datetime.utcnow)


@dataclass
class PendingApprovalContext:
    approval_id: str
    action: str
    risk_level: str
    requested_at: datetime = field(default_factory=datetime.utcnow)
    # False (default): the existing command-level flow — SessionManager
    # re-runs the whole command via _execute_pending_task() once granted.
    # True: a mid-loop tool-call approval — a running AgentLoop is already
    # blocked in wait_for_tool_approval() for this exact id, so
    # SessionManager._handle_approval_response must NOT re-run anything; the
    # loop resumes itself once the approval resolves.
    is_tool_call: bool = False


class ConversationContext:
    """
    Holds the live in-memory state of an active conversation.
    Persisted to DB by MemoryManager at turn boundaries.
    """

    def __init__(self, session_id: str, workspace_path: str | None = None) -> None:
        self.session_id = session_id
        self.workspace_path = workspace_path
        self.turns: list[Turn] = []
        self.pending_approval: Optional[PendingApprovalContext] = None
        self.pending_clarification: Optional[str] = None  # The clarification question text
        # Low-confidence guess awaiting a yes/no answer
        self.pending_low_confidence_text: Optional[str] = None
        self.current_task: Optional[str] = None
        # Agentic Core: the active Plan (if any) and the AgentLoop's progress
        # through it — one flat observation log plus per-step completion state
        # on the Plan's own Step objects (see set_plan/record_observation).
        self.plan: Optional[Plan] = None
        self.current_step_index: int = 0
        self.observations: list[str] = []
        self.metadata: dict[str, Any] = {}
        self.created_at = datetime.utcnow()
        self.last_activity = datetime.utcnow()

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append(Turn(role=role, content=content))
        self.last_activity = datetime.utcnow()

    def set_pending_approval(
        self, approval_id: str, action: str, risk_level: str, is_tool_call: bool = False
    ) -> None:
        self.pending_approval = PendingApprovalContext(
            approval_id=approval_id,
            action=action,
            risk_level=risk_level,
            is_tool_call=is_tool_call,
        )

    def clear_pending_approval(self) -> None:
        self.pending_approval = None

    def set_pending_clarification(self, question: str) -> None:
        self.pending_clarification = question

    def clear_pending_clarification(self) -> None:
        self.pending_clarification = None

    def set_pending_low_confidence(self, text: str) -> None:
        self.pending_low_confidence_text = text

    def clear_pending_low_confidence(self) -> None:
        self.pending_low_confidence_text = None

    def recent_turns(self, n: int = 10) -> list[dict[str, str]]:
        return [{"role": t.role, "content": t.content} for t in self.turns[-n:]]

    def seconds_since_activity(self) -> float:
        return (datetime.utcnow() - self.last_activity).total_seconds()

    def set_plan(self, plan: Plan) -> None:
        """Adopt a freshly-generated Plan and reset AgentLoop progress tracking."""
        self.plan = plan
        self.current_step_index = 0
        self.observations = []

    def clear_plan(self) -> None:
        self.plan = None
        self.current_step_index = 0
        self.observations = []

    def record_observation(self, observation: str) -> None:
        """
        Record what happened during one AgentLoop iteration.

        Always appends to the flat observation log. If the active plan still
        has an un-completed step at the current index, mark it completed with
        this observation — the loop may take more iterations than the plan
        anticipated, in which case later observations just accumulate in the
        log without a step to attach to.
        """
        self.observations.append(observation)
        if self.plan is not None and self.current_step_index < len(self.plan.steps):
            step = self.plan.steps[self.current_step_index]
            step.completed = True
            step.observation = observation
            self.current_step_index += 1
