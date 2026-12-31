"""
Unit tests — AgentLoop (Agentic Core: observe -> think -> act, per-tool
security gating, audit, and event publishing).
"""
from __future__ import annotations

import asyncio

import pytest
from anthropic.types import TextBlock, ToolUseBlock

from raw.agents.agent_loop.agent_loop import AgentLoop
from raw.agents.supervisor.models import Plan, Step
from raw.audit.audit_logger import AuditLogger
from raw.config.settings import SecurityConfig, WorkspaceSecurityConfig
from raw.conversation.context.conversation_context import ConversationContext
from raw.core.lifecycle.event_bus import EventBus, EventType
from raw.security.permissions.classifier import RiskLevel
from raw.security.policies.security_policy import SecurityPolicy
from raw.tests.unit.test_agents.fakes import (
    RecordingFakeStreamFactory,
    SequencedFakeStreamFactory,
    make_message,
    make_wired_adapter,
)
from raw.tools.registry.base_tool import BaseTool, ToolResult
from raw.tools.registry.tool_registry import ToolRegistry


class _RecordingTool(BaseTool):
    """A configurable stub tool that records every execute() call it receives."""

    def __init__(self, name: str, risk: RiskLevel, output: str = "ok") -> None:
        self.name = name
        self.description = f"{name} tool"
        self.input_schema = {"type": "object", "properties": {}}
        self._risk = risk
        self._output = output
        self.calls: list[dict] = []

    async def execute(self, **kwargs: object) -> ToolResult:
        self.calls.append(kwargs)
        return ToolResult(success=True, output=self._output)

    async def validate(self, **kwargs: object) -> tuple[bool, str]:
        return (True, "")

    def classify_risk(self, **kwargs: object) -> RiskLevel:
        return self._risk


class _RaisingTool(BaseTool):
    name = "raising_tool"
    description = "Always raises."
    input_schema = {"type": "object", "properties": {}}

    async def execute(self, **kwargs: object) -> ToolResult:
        raise RuntimeError("boom")

    async def validate(self, **kwargs: object) -> tuple[bool, str]:
        return (True, "")

    def classify_risk(self, **kwargs: object) -> RiskLevel:
        return RiskLevel.SAFE


@pytest.fixture
def registry() -> ToolRegistry:
    return ToolRegistry()


@pytest.fixture
def security(tmp_path) -> SecurityPolicy:
    cfg = SecurityConfig(workspace=WorkspaceSecurityConfig(allowed_dirs=[str(tmp_path)]))
    return SecurityPolicy(config=cfg)


@pytest.fixture
async def audit(tmp_path) -> AuditLogger:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    await logger.initialize()
    return logger


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def adapter():
    return make_wired_adapter()


@pytest.fixture
def agent_loop(adapter, registry, security, audit, bus) -> AgentLoop:
    return AgentLoop(
        claude_adapter=adapter,
        tool_registry=registry,
        security=security,
        audit=audit,
        event_bus=bus,
        max_iterations=5,
    )


@pytest.fixture
def context() -> ConversationContext:
    return ConversationContext("sess-1")


def _resolve_soon(security: SecurityPolicy, approval_id: str, response: str) -> None:
    """Schedule (fire-and-forget) a concurrent approval response, mimicking a
    voice/UI reply arriving from a completely separate coroutine while
    AgentLoop is blocked in wait_for_tool_approval."""

    async def _resolve() -> None:
        await security.process_approval_response(approval_id, response)

    asyncio.create_task(_resolve())


class TestAgentLoopBasicFlow:
    async def test_returns_final_text_when_no_tool_use(self, agent_loop, adapter, context):
        message = make_message([TextBlock(type="text", text="Here are the results.")], "end_turn")
        adapter._client.messages.stream = RecordingFakeStreamFactory(message)

        plan = Plan(intent="answer directly", steps=[])
        result = await agent_loop.run("what's 2+2?", plan, context, "sess-1")

        assert result.text == "Here are the results."
        assert result.needs_clarification is False
        assert result.iterations == 1

    async def test_identifies_itself_as_the_caller(self, agent_loop, adapter, context):
        """So the activity log can tell an AgentLoop iteration apart from a
        Planner call — both otherwise look identical (same adapter method,
        same model). `caller` is consumed by ClaudeAdapter itself (fed to
        on_api_call), not forwarded into the SDK request kwargs."""
        message = make_message([TextBlock(type="text", text="Final.")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        adapter._client.messages.stream = factory
        records = []

        async def collect(record):
            records.append(record)

        adapter._on_api_call = collect

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("do something", plan, context, "sess-1")

        assert records[0].caller == "agent_loop"

    async def test_seeds_messages_from_context_history(self, agent_loop, adapter, context):
        context.add_turn("user", "earlier question")
        context.add_turn("assistant", "earlier answer")
        message = make_message([TextBlock(type="text", text="Final.")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        adapter._client.messages.stream = factory

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("follow-up", plan, context, "sess-1")

        sent = factory.calls[0]["messages"]
        assert sent[0] == {"role": "user", "content": "earlier question"}
        assert sent[-1] == {"role": "user", "content": "follow-up"}

    async def test_passes_registered_tool_schemas(self, agent_loop, adapter, registry, context):
        registry.register(_RecordingTool("safe_tool", RiskLevel.SAFE))
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        adapter._client.messages.stream = factory

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("x", plan, context, "sess-1")

        assert factory.calls[0]["tools"] == registry.schemas()

    async def test_final_question_sets_needs_clarification(self, agent_loop, adapter, context):
        message = make_message(
            [TextBlock(type="text", text="Which of these three results should I focus on?")],
            "end_turn",
        )
        adapter._client.messages.stream = RecordingFakeStreamFactory(message)

        plan = Plan(intent="x", steps=[])
        result = await agent_loop.run("do something ambiguous", plan, context, "sess-1")

        assert result.needs_clarification is True
        assert result.clarification_question == "Which of these three results should I focus on?"


class TestAgentLoopSafeToolCalls:
    async def test_executes_automatically_and_feeds_result_back(
        self, agent_loop, adapter, registry, context
    ):
        tool = _RecordingTool("safe_tool", RiskLevel.SAFE, output="tool output here")
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="safe_tool", input={"x": 1})], "tool_use"
        )
        msg2 = make_message([TextBlock(type="text", text="All done.")], "end_turn")
        factory = SequencedFakeStreamFactory([msg1, msg2])
        adapter._client.messages.stream = factory

        plan = Plan(intent="do a safe thing", steps=[Step(description="call safe_tool")])
        result = await agent_loop.run("do the safe thing", plan, context, "sess-1")

        assert result.text == "All done."
        assert result.iterations == 2
        assert tool.calls == [{"x": 1}]
        second_call_messages = factory.calls[1]["messages"]
        assert any(
            m["role"] == "user"
            and isinstance(m["content"], list)
            and any(
                b.get("type") == "tool_result" and b["tool_use_id"] == "t1" for b in m["content"]
            )
            for m in second_call_messages
        )

    async def test_unknown_tool_name_produces_error_result_and_continues(
        self, agent_loop, adapter, context
    ):
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="ghost_tool", input={})], "tool_use"
        )
        msg2 = make_message(
            [TextBlock(type="text", text="I could not find that tool.")], "end_turn"
        )
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        plan = Plan(intent="x", steps=[])
        result = await agent_loop.run("do something with ghost_tool", plan, context, "sess-1")

        assert result.text == "I could not find that tool."
        assert result.iterations == 2

    async def test_tool_execution_exception_produces_error_result(
        self, agent_loop, adapter, registry, context
    ):
        registry.register(_RaisingTool())
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="raising_tool", input={})], "tool_use"
        )
        msg2 = make_message(
            [TextBlock(type="text", text="That failed, here's what I know.")], "end_turn"
        )
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        plan = Plan(intent="x", steps=[])
        result = await agent_loop.run("try the raising tool", plan, context, "sess-1")

        assert result.text == "That failed, here's what I know."

    async def test_stops_at_max_iterations_without_hanging(
        self, adapter, registry, security, audit, bus, context
    ):
        tool = _RecordingTool("safe_tool", RiskLevel.SAFE, output="still going")
        registry.register(tool)
        always_tool_use = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="safe_tool", input={})], "tool_use"
        )
        adapter._client.messages.stream = RecordingFakeStreamFactory(always_tool_use)

        loop = AgentLoop(
            claude_adapter=adapter,
            tool_registry=registry,
            security=security,
            audit=audit,
            event_bus=bus,
            max_iterations=3,
        )
        plan = Plan(intent="x", steps=[])
        result = await loop.run("keep going forever", plan, context, "sess-1")

        assert result.iterations == 3
        assert len(tool.calls) == 3


class TestAgentLoopApprovalGating:
    async def test_sensitive_tool_call_pauses_then_executes_when_approved(
        self, agent_loop, adapter, registry, security, context
    ):
        tool = _RecordingTool("sensitive_tool", RiskLevel.SENSITIVE, output="did the thing")
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="sensitive_tool", input={"target": "x"})],
            "tool_use",
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        pause_calls = []
        resume_calls = []

        async def on_pause(approval_id, description, risk_level):
            pause_calls.append((approval_id, description, risk_level))
            _resolve_soon(security, approval_id, "approve")

        async def on_resume():
            resume_calls.append(True)

        plan = Plan(intent="x", steps=[])
        result = await agent_loop.run(
            "do the sensitive thing",
            plan,
            context,
            "sess-1",
            on_pause_for_approval=on_pause,
            on_resume=on_resume,
        )

        assert result.text == "Done."
        assert tool.calls == [{"target": "x"}]
        assert len(pause_calls) == 1
        assert pause_calls[0][2] == "SENSITIVE"
        assert resume_calls == [True]

    async def test_sensitive_tool_call_denied_does_not_execute(
        self, agent_loop, adapter, registry, security, context
    ):
        tool = _RecordingTool("sensitive_tool", RiskLevel.SENSITIVE)
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="sensitive_tool", input={"target": "x"})],
            "tool_use",
        )
        msg2 = make_message(
            [TextBlock(type="text", text="Understood, I will not do that.")], "end_turn"
        )
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        async def on_pause(approval_id, description, risk_level):
            _resolve_soon(security, approval_id, "no")

        plan = Plan(intent="x", steps=[])
        result = await agent_loop.run(
            "do the sensitive thing", plan, context, "sess-1", on_pause_for_approval=on_pause
        )

        assert result.text == "Understood, I will not do that."
        assert tool.calls == []

    async def test_pending_approval_marked_as_tool_call_during_pause(
        self, agent_loop, adapter, registry, security, context
    ):
        tool = _RecordingTool("sensitive_tool", RiskLevel.SENSITIVE)
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="sensitive_tool", input={})], "tool_use"
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        captured = {}

        async def on_pause(approval_id, description, risk_level):
            captured["is_tool_call"] = context.pending_approval.is_tool_call
            _resolve_soon(security, approval_id, "approve")

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("x", plan, context, "sess-1", on_pause_for_approval=on_pause)

        assert captured["is_tool_call"] is True
        assert context.pending_approval is None


class TestAgentLoopContextIntegration:
    async def test_records_observation_and_marks_plan_step_complete(
        self, agent_loop, adapter, registry, context
    ):
        tool = _RecordingTool("safe_tool", RiskLevel.SAFE, output="observed output")
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="safe_tool", input={})], "tool_use"
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        plan = Plan(intent="x", steps=[Step(description="call safe_tool")])
        context.set_plan(plan)
        await agent_loop.run("x", plan, context, "sess-1")

        assert context.observations == ["observed output"]
        assert plan.steps[0].completed is True


class TestAgentLoopAudit:
    async def test_audits_safe_tool_call_with_session_id_and_args(
        self, agent_loop, adapter, registry, audit, context
    ):
        tool = _RecordingTool("safe_tool", RiskLevel.SAFE, output="ok")
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="safe_tool", input={"path": "notes.txt"})],
            "tool_use",
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("x", plan, context, "sess-42")

        entries = await audit.recent(10)
        tool_entries = [e for e in entries if e["tool"] == "safe_tool"]
        assert len(tool_entries) == 1
        assert tool_entries[0]["session_id"] == "sess-42"
        assert tool_entries[0]["risk_level"] == "SAFE"
        assert tool_entries[0]["result"] == "success"
        assert tool_entries[0]["tool_args"] == {"path": "notes.txt"}

    async def test_masks_secret_looking_args_before_audit(
        self, agent_loop, adapter, registry, audit, context
    ):
        tool = _RecordingTool("safe_tool", RiskLevel.SAFE, output="ok")
        registry.register(tool)
        secret_arg = "api_key=sk-ant-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        msg1 = make_message(
            [
                ToolUseBlock(
                    type="tool_use", id="t1", name="safe_tool", input={"content": secret_arg}
                )
            ],
            "tool_use",
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("x", plan, context, "sess-1")

        entries = await audit.recent(10)
        tool_entry = next(e for e in entries if e["tool"] == "safe_tool")
        assert "sk-ant-" not in str(tool_entry["tool_args"])

    async def test_audits_denied_tool_call(
        self, agent_loop, adapter, registry, security, audit, context
    ):
        tool = _RecordingTool("sensitive_tool", RiskLevel.SENSITIVE)
        registry.register(tool)
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="sensitive_tool", input={})], "tool_use"
        )
        msg2 = make_message([TextBlock(type="text", text="OK, skipping.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        async def on_pause(approval_id, description, risk_level):
            _resolve_soon(security, approval_id, "no")

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("x", plan, context, "sess-1", on_pause_for_approval=on_pause)

        entries = await audit.recent(10)
        tool_entry = next(e for e in entries if e["tool"] == "sensitive_tool")
        assert tool_entry["approval_status"] == "denied"
        assert tool_entry["result"] == "denied"


class TestAgentLoopEvents:
    async def test_publishes_execution_lifecycle_events(
        self, agent_loop, adapter, registry, bus, context
    ):
        registry.register(_RecordingTool("safe_tool", RiskLevel.SAFE, output="ok"))
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="safe_tool", input={})], "tool_use"
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        events = []

        async def record(event):
            events.append(event)

        lifecycle_events = (
            EventType.EXECUTION_STARTED,
            EventType.EXECUTION_PROGRESS,
            EventType.EXECUTION_COMPLETE,
        )
        for et in lifecycle_events:
            bus.subscribe(et, record)
        await bus.start()

        plan = Plan(intent="research something", steps=[])
        await agent_loop.run("x", plan, context, "sess-1")
        await bus.stop()

        types_seen = [e.type for e in events]
        assert EventType.EXECUTION_STARTED in types_seen
        assert EventType.EXECUTION_PROGRESS in types_seen
        assert EventType.EXECUTION_COMPLETE in types_seen

    async def test_publishes_approval_needed_event(
        self, agent_loop, adapter, registry, security, bus, context
    ):
        registry.register(_RecordingTool("sensitive_tool", RiskLevel.SENSITIVE))
        msg1 = make_message(
            [ToolUseBlock(type="tool_use", id="t1", name="sensitive_tool", input={})], "tool_use"
        )
        msg2 = make_message([TextBlock(type="text", text="Done.")], "end_turn")
        adapter._client.messages.stream = SequencedFakeStreamFactory([msg1, msg2])

        events = []

        async def record(event):
            events.append(event)

        bus.subscribe(EventType.APPROVAL_NEEDED, record)
        await bus.start()

        async def on_pause(approval_id, description, risk_level):
            _resolve_soon(security, approval_id, "approve")

        plan = Plan(intent="x", steps=[])
        await agent_loop.run("x", plan, context, "sess-1", on_pause_for_approval=on_pause)
        await bus.stop()

        assert len(events) == 1
        assert events[0].payload["risk"] == "SENSITIVE"
