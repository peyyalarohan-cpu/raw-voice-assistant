"""Unit tests — Planner (Agentic Core: one structured plan per user command)."""
from __future__ import annotations

from anthropic.types import TextBlock, ToolUseBlock

from raw.agents.supervisor.planner import PLANNER_TOOL_NAME, Planner
from raw.tests.unit.test_agents.fakes import (
    RecordingFakeStreamFactory,
    make_message,
    make_wired_adapter,
)


def _tool_use(**input_overrides) -> ToolUseBlock:
    default_input = {
        "intent": "Research top destinations in Japan",
        "steps": [
            {"description": "Search Google for the query", "tool": "browser"},
            {"description": "Read the top results", "tool": "browser"},
        ],
        "needs_clarification": False,
        "requires_browser": True,
        "requires_network": True,
    }
    default_input.update(input_overrides)
    return ToolUseBlock(
        type="tool_use", id="toolu_plan_1", name=PLANNER_TOOL_NAME, input=default_input
    )


class TestPlannerHappyPath:
    async def test_plan_builds_structured_plan_from_forced_tool_call(self):
        adapter = make_wired_adapter()
        message = make_message([_tool_use()], "tool_use")
        factory = RecordingFakeStreamFactory(message)
        adapter._client.messages.stream = factory
        planner = Planner(adapter)

        plan = await planner.plan(
            "Open Chrome and search for the Top 10 places to visit in Japan"
        )

        assert plan.intent == "Research top destinations in Japan"
        assert len(plan.steps) == 2
        assert plan.steps[0].description == "Search Google for the query"
        assert plan.steps[0].tool == "browser"
        assert plan.needs_clarification is False
        assert plan.requires_browser is True
        assert plan.requires_network is True

    async def test_plan_forces_the_emit_plan_tool_choice(self):
        adapter = make_wired_adapter()
        factory = RecordingFakeStreamFactory(make_message([_tool_use()], "tool_use"))
        adapter._client.messages.stream = factory
        planner = Planner(adapter)

        await planner.plan("do something")

        assert factory.calls[0]["tool_choice"] == {"type": "tool", "name": PLANNER_TOOL_NAME}
        assert factory.calls[0]["tools"][0]["name"] == PLANNER_TOOL_NAME

    async def test_plan_identifies_itself_as_the_caller(self):
        """So the activity log can tell a planning call apart from an
        AgentLoop iteration — both otherwise look identical (same adapter
        method, same model). `caller` is consumed by ClaudeAdapter itself
        (fed to on_api_call), not forwarded into the SDK request kwargs."""
        adapter = make_wired_adapter()
        factory = RecordingFakeStreamFactory(make_message([_tool_use()], "tool_use"))
        adapter._client.messages.stream = factory
        records = []

        async def collect(record):
            records.append(record)

        adapter._on_api_call = collect
        planner = Planner(adapter)

        await planner.plan("do something")

        assert records[0].caller == "planner"

    async def test_plan_includes_command_in_messages(self):
        adapter = make_wired_adapter()
        factory = RecordingFakeStreamFactory(make_message([_tool_use()], "tool_use"))
        adapter._client.messages.stream = factory
        planner = Planner(adapter)

        await planner.plan("search for cats")

        sent_messages = factory.calls[0]["messages"]
        assert sent_messages[-1] == {"role": "user", "content": "search for cats"}

    async def test_plan_prepends_conversation_history(self):
        adapter = make_wired_adapter()
        factory = RecordingFakeStreamFactory(make_message([_tool_use()], "tool_use"))
        adapter._client.messages.stream = factory
        planner = Planner(adapter)
        history = [{"role": "user", "content": "earlier turn"}]

        await planner.plan("follow-up command", history=history)

        sent_messages = factory.calls[0]["messages"]
        assert sent_messages[0] == {"role": "user", "content": "earlier turn"}
        assert sent_messages[-1] == {"role": "user", "content": "follow-up command"}


class TestPlannerClarification:
    async def test_plan_with_needs_clarification_sets_question(self):
        adapter = make_wired_adapter()
        message = make_message(
            [
                _tool_use(
                    intent="Change wallpaper",
                    steps=[],
                    needs_clarification=True,
                    clarification_question="Which category — nature, anime, or cyberpunk?",
                    requires_browser=False,
                    requires_network=False,
                )
            ],
            "tool_use",
        )
        adapter._client.messages.stream = RecordingFakeStreamFactory(message)
        planner = Planner(adapter)

        plan = await planner.plan("Change my wallpaper")

        assert plan.needs_clarification is True
        assert plan.clarification_question == "Which category — nature, anime, or cyberpunk?"
        assert plan.steps == []


class TestPlannerDegradesGracefully:
    async def test_plan_falls_back_when_model_did_not_call_the_tool(self):
        # Forced tool_choice should always call the tool, but the loop must
        # not crash the conversation on the rare/unexpected case it doesn't.
        adapter = make_wired_adapter()
        message = make_message(
            [TextBlock(type="text", text="I'm not sure how to plan this.")], "end_turn"
        )
        adapter._client.messages.stream = RecordingFakeStreamFactory(message)
        planner = Planner(adapter)

        plan = await planner.plan("do something ambiguous")

        assert plan.intent == "do something ambiguous"
        assert plan.steps == []
        assert plan.needs_clarification is False

    async def test_plan_defaults_missing_optional_fields(self):
        adapter = make_wired_adapter()
        # Model calls the tool but omits everything except the required intent.
        minimal = ToolUseBlock(
            type="tool_use", id="toolu_2", name=PLANNER_TOOL_NAME, input={"intent": "Just do it"}
        )
        adapter._client.messages.stream = RecordingFakeStreamFactory(
            make_message([minimal], "tool_use")
        )
        planner = Planner(adapter)

        plan = await planner.plan("do something")

        assert plan.intent == "Just do it"
        assert plan.steps == []
        assert plan.needs_clarification is False
        assert plan.clarification_question is None
        assert plan.requires_browser is False
        assert plan.requires_network is False
