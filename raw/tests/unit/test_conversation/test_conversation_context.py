"""Unit tests — ConversationContext (backfilling pre-existing gap + Agentic Core plan tracking)."""
from __future__ import annotations

from raw.agents.supervisor.models import Plan, Step
from raw.conversation.context.conversation_context import ConversationContext


class TestConversationContextTurns:
    def test_add_turn_appends_and_updates_activity(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.add_turn("user", "search for cats")
        assert len(ctx.turns) == 1
        assert ctx.turns[0].role == "user"
        assert ctx.turns[0].content == "search for cats"

    def test_recent_turns_returns_role_content_dicts(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.add_turn("user", "hello")
        ctx.add_turn("assistant", "hi there")
        assert ctx.recent_turns(10) == [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi there"},
        ]

    def test_recent_turns_respects_limit(self) -> None:
        ctx = ConversationContext("sess-1")
        for i in range(5):
            ctx.add_turn("user", f"msg{i}")
        assert len(ctx.recent_turns(2)) == 2
        assert ctx.recent_turns(2)[-1]["content"] == "msg4"


class TestConversationContextPendingState:
    def test_pending_approval_set_and_clear(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.set_pending_approval(approval_id="a1", action="delete file", risk_level="CRITICAL")
        assert ctx.pending_approval is not None
        assert ctx.pending_approval.approval_id == "a1"
        ctx.clear_pending_approval()
        assert ctx.pending_approval is None

    def test_pending_approval_defaults_to_command_level(self) -> None:
        # is_tool_call=False (default) is the existing command-level approval
        # flow; SessionManager._handle_approval_response uses this flag to
        # decide whether to re-run the whole command or leave a running
        # AgentLoop's own wait_for_tool_approval to resume it.
        ctx = ConversationContext("sess-1")
        ctx.set_pending_approval(approval_id="a1", action="write file", risk_level="SENSITIVE")
        assert ctx.pending_approval.is_tool_call is False

    def test_pending_approval_can_be_marked_as_tool_call(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.set_pending_approval(
            approval_id="a1", action="browser.submit_form", risk_level="SENSITIVE",
            is_tool_call=True,
        )
        assert ctx.pending_approval.is_tool_call is True

    def test_pending_clarification_set_and_clear(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.set_pending_clarification("Which browser?")
        assert ctx.pending_clarification == "Which browser?"
        ctx.clear_pending_clarification()
        assert ctx.pending_clarification is None

    def test_pending_low_confidence_set_and_clear(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.set_pending_low_confidence("open crome")
        assert ctx.pending_low_confidence_text == "open crome"
        ctx.clear_pending_low_confidence()
        assert ctx.pending_low_confidence_text is None


class TestConversationContextPlan:
    """Agentic Core: tracking the active Plan and AgentLoop progress through it."""

    def test_new_context_has_no_plan(self) -> None:
        ctx = ConversationContext("sess-1")
        assert ctx.plan is None
        assert ctx.current_step_index == 0
        assert ctx.observations == []

    def test_set_plan_stores_it_and_resets_progress(self) -> None:
        ctx = ConversationContext("sess-1")
        plan = Plan(intent="Research Japan travel", steps=[Step(description="search")])
        ctx.set_plan(plan)
        assert ctx.plan is plan
        assert ctx.current_step_index == 0
        assert ctx.observations == []

    def test_record_observation_appends_and_advances_step(self) -> None:
        ctx = ConversationContext("sess-1")
        plan = Plan(
            intent="Research Japan travel",
            steps=[Step(description="search"), Step(description="read results")],
        )
        ctx.set_plan(plan)

        ctx.record_observation("Ran search, got 10 results.")

        assert ctx.observations == ["Ran search, got 10 results."]
        assert ctx.current_step_index == 1
        assert plan.steps[0].completed is True
        assert plan.steps[0].observation == "Ran search, got 10 results."
        assert plan.steps[1].completed is False

    def test_record_observation_beyond_planned_steps_does_not_crash(self) -> None:
        # The agent loop may take more tool calls than the plan anticipated.
        # The observation log is unbounded, but current_step_index is a
        # progress indicator over the plan's own steps ("2 of 5") — it caps at
        # len(steps) rather than counting past the end of a finite list.
        ctx = ConversationContext("sess-1")
        ctx.set_plan(Plan(intent="Simple task", steps=[Step(description="one step")]))
        ctx.record_observation("first")
        ctx.record_observation("second — beyond the single planned step")
        assert ctx.observations == ["first", "second — beyond the single planned step"]
        assert ctx.current_step_index == 1

    def test_record_observation_with_no_plan_still_appends(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.record_observation("no plan was ever set")
        assert ctx.observations == ["no plan was ever set"]

    def test_clear_plan_resets_everything(self) -> None:
        ctx = ConversationContext("sess-1")
        ctx.set_plan(Plan(intent="x", steps=[Step(description="a")]))
        ctx.record_observation("done")
        ctx.clear_plan()
        assert ctx.plan is None
        assert ctx.current_step_index == 0
        assert ctx.observations == []
