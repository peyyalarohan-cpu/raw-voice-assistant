"""
Unit tests — SessionManager (backfilling a pre-existing coverage gap +
Agentic Core integration: Planner/AgentLoop routing, per-tool approval
branching, and state-machine coordination around a mid-loop pause).

Most tests use lightweight fake Planner/AgentLoop doubles — SessionManager's
own branching logic is what's under test here, not Planner/AgentLoop's
internals (each has its own thorough test suite). One true end-to-end test
at the bottom wires the REAL Planner + AgentLoop + a faked Claude SDK stream
to catch wiring/signature mistakes the fakes would hide.
"""
from __future__ import annotations

import asyncio

import pytest
from anthropic.types import TextBlock, ToolUseBlock

from raw.agents.agent_loop.agent_loop import AgentLoop, AgentLoopResult
from raw.agents.supervisor.models import Plan
from raw.audit.audit_logger import AuditLogger
from raw.config.settings import SecurityConfig, WorkspaceSecurityConfig
from raw.conversation.session_manager.session_manager import SessionManager
from raw.conversation.state_machine.states import ConversationState
from raw.core.lifecycle.event_bus import Event, EventBus, EventType
from raw.memory.conversation_history.history_manager import MemoryManager
from raw.memory.persistence.database import Database
from raw.security.permissions.classifier import RiskLevel
from raw.security.policies.security_policy import SecurityPolicy
from raw.tests.unit.test_agents.fakes import (
    RecordingFakeStreamFactory,
    SequencedFakeStreamFactory,
    make_message,
    make_wired_adapter,
)
from raw.tools.registry.tool_registry import ToolRegistry


class _FakePlanner:
    """Returns fixed Plan(s) for successive calls (or raises); records what it
    was asked.

    Given a single Plan, returns it for every call (the common case). Given a
    list, returns each in sequence — repeating the last entry for any calls
    beyond the list's length — for tests where a follow-up command must get a
    DIFFERENT plan than the first (e.g. resolving a clarification)."""

    def __init__(
        self, plan: Plan | list[Plan] | None = None, raises: Exception | None = None
    ) -> None:
        self._plans = [] if plan is None else (plan if isinstance(plan, list) else [plan])
        self.raises = raises
        self.calls: list[tuple[str, list | None]] = []

    async def plan(self, command: str, history=None) -> Plan:
        self.calls.append((command, history))
        if self.raises:
            raise self.raises
        index = min(len(self.calls) - 1, len(self._plans) - 1)
        return self._plans[index]


class _SlowFakePlanner:
    """A fake Planner whose .plan() blocks on an asyncio.Event until the test
    releases it — lets a test deterministically create a window where a
    SECOND command arrives while the FIRST is still "in flight" inside
    Planner.plan(), reproducing the real-world race between the voice loop
    and the UI's command handler hitting SessionManager concurrently."""

    def __init__(self, plan_to_return: Plan, release: asyncio.Event) -> None:
        self.plan_to_return = plan_to_return
        self._release = release
        self.calls: list[str] = []

    async def plan(self, command: str, history=None) -> Plan:
        self.calls.append(command)
        await self._release.wait()
        return self.plan_to_return


class _FakeAgentLoop:
    """Returns a fixed AgentLoopResult (or raises); records what it was asked
    and exposes the pause/resume hooks it was given so a test can invoke them
    directly to simulate a mid-loop approval pause."""

    def __init__(
        self, result: AgentLoopResult | None = None, raises: Exception | None = None
    ) -> None:
        self.result_to_return = result
        self.raises = raises
        self.calls: list[tuple[str, Plan, str]] = []
        self.captured_pause_hook = None
        self.captured_resume_hook = None

    async def run(
        self, command, plan, context, session_id, on_pause_for_approval=None, on_resume=None
    ):
        self.calls.append((command, plan, session_id))
        self.captured_pause_hook = on_pause_for_approval
        self.captured_resume_hook = on_resume
        if self.raises:
            raise self.raises
        return self.result_to_return


@pytest.fixture
async def db(tmp_path) -> Database:
    database = Database(tmp_path / "raw.db")
    await database.initialize()
    return database


@pytest.fixture
def memory(db) -> MemoryManager:
    return MemoryManager(db, max_history=50, max_commands=100)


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
async def bus():
    # Simulates main.py's TTS engine wiring: immediately "finish speaking"
    # whenever SessionManager requests it, so _speak() never actually waits
    # out its 30s timeout in tests.
    b = EventBus()

    async def auto_complete_tts(event: Event) -> None:
        await b.publish(Event(type=EventType.TTS_SPEAK_COMPLETE, source="fake_tts"))

    b.subscribe(EventType.TTS_SPEAK_REQUEST, auto_complete_tts)
    await b.start()
    yield b
    await b.stop()


def _make_session(
    bus, security, memory, audit, planner, agent_loop, planner_enabled=True
) -> SessionManager:
    return SessionManager(
        session_id="sess-1",
        event_bus=bus,
        claude_adapter=make_wired_adapter(),
        security=security,
        memory=memory,
        audit=audit,
        planner=planner,
        agent_loop=agent_loop,
        workspace_path=None,
        timeout_seconds=30,
        long_task_threshold=1000,  # keep progress-message task from ever firing in tests
        progress_interval=1000,
        confidence_threshold=0.65,
        max_retries=3,
        planner_enabled=planner_enabled,
    )


@pytest.fixture
def no_op_plan() -> Plan:
    return Plan(intent="do the thing", steps=[])


@pytest.fixture
def session(bus, security, memory, audit, no_op_plan):
    planner = _FakePlanner(no_op_plan)
    agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="All done.", iterations=1))
    return _make_session(bus, security, memory, audit, planner, agent_loop)


class TestWakeAndListening:
    async def test_handle_wake_greets_and_moves_to_listening(self, session):
        await session.handle_wake()
        assert session.state == ConversationState.LISTENING

    async def test_cancel_listening_returns_to_idle(self, session):
        await session.handle_wake()
        await session.cancel_listening()
        assert session.state == ConversationState.IDLE

    async def test_wake_during_active_interaction_restarts_cleanly(self, session):
        await session.handle_wake()
        await session.handle_wake()  # should not raise InvalidTransitionError
        assert session.state == ConversationState.LISTENING


class TestTextCommandEntryPoint:
    """handle_text_command() — the UI chat box's entry point. Unlike
    handle_wake(), it skips the spoken "How can I help?" greeting (the user
    already typed their full input directly) but still legally walks the
    state machine through WAKE_DETECTED/LISTENING first so the existing,
    fully-tested handle_transcription() logic applies unchanged."""

    async def test_fresh_command_from_idle_is_processed_without_spoken_greeting(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Found 10 destinations."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_text_command("search for cats")

        assert planner.calls[0][0] == "search for cats"
        assert session.state == ConversationState.IDLE
        spoken = [t.content for t in session._context.turns if t.role == "assistant"]
        assert "How can I help?" not in spoken

    async def test_typed_reply_to_a_clarification_is_processed_as_the_next_command(
        self, bus, security, memory, audit
    ):
        # Matches voice's existing behavior exactly: a reply to a pending
        # clarification isn't specially parsed — pending_clarification is
        # just cleared and the reply text is planned as the next command.
        clarifying_plan = Plan(
            intent="change wallpaper",
            needs_clarification=True,
            clarification_question="Which category?",
        )
        actionable_plan = Plan(intent="apply cyberpunk wallpaper", steps=[])
        planner = _FakePlanner([clarifying_plan, actionable_plan])
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Applied cyberpunk wallpaper."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_text_command("change my wallpaper")
        assert session.state == ConversationState.WAITING_FOR_RESPONSE
        assert session._context.pending_clarification == "Which category?"

        await session.handle_text_command("cyberpunk")

        assert len(planner.calls) == 2
        assert planner.calls[1][0] == "cyberpunk"
        assert session._context.pending_clarification is None

    async def test_command_while_mid_flow_restarts_cleanly(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)
        # Force the state machine into a busy state without going through the
        # full flow, to simulate "a command arrives while RAW is executing".
        session._state_machine.transition(ConversationState.WAKE_DETECTED)
        session._state_machine.transition(ConversationState.LISTENING)
        session._state_machine.transition(ConversationState.TRANSCRIBING)
        session._state_machine.transition(ConversationState.UNDERSTANDING)
        session._state_machine.transition(ConversationState.EXECUTING)

        await session.handle_text_command("a brand new command")  # must not raise

        assert session.state == ConversationState.IDLE
        assert planner.calls[-1][0] == "a brand new command"


class TestLowConfidenceFlow:
    async def test_low_confidence_asks_did_you_mean(self, session):
        await session.handle_wake()
        await session.handle_transcription("open crome", confidence=0.2)
        assert session.state == ConversationState.WAITING_FOR_RESPONSE

    async def test_second_low_confidence_utterance_is_treated_as_the_answer(self, session):
        # Pre-existing behavior (unmodified here): pending_low_confidence_text
        # is set by the FIRST low-confidence hit, so handle_transcription's
        # very next call always short-circuits into
        # _handle_low_confidence_response (the yes/no handler) regardless of
        # ITS OWN confidence — "mumble" isn't affirmative, so this cancels
        # after just one round. This means _low_conf_attempts >=
        # max_retries ("Sorry, I didn't catch that... give up") is
        # effectively unreachable via this path: every reachable branch of
        # _handle_low_confidence_response resets the counter to 0 before
        # returning. Documented as a discovered pre-existing quirk, not
        # something this Agentic Core change fixes.
        await session.handle_wake()
        await session.handle_transcription("mumble", confidence=0.1)
        assert session.state == ConversationState.WAITING_FOR_RESPONSE

        await session.handle_transcription("mumble", confidence=0.1)
        assert session.state == ConversationState.IDLE


class TestLowConfidenceResolution:
    """Separated so each test gets its own fresh planner/agent_loop fakes,
    since these tests need to inspect what the fakes were called with."""

    async def test_affirmative_answer_runs_the_original_command(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("open crome", confidence=0.2)
        await session.handle_transcription("yes", confidence=0.9)

        assert planner.calls[0][0] == "open crome"
        assert session.state == ConversationState.IDLE

    async def test_negative_answer_cancels_without_running_anything(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("open crome", confidence=0.2)
        await session.handle_transcription("no", confidence=0.9)

        assert planner.calls == []
        assert session.state == ConversationState.IDLE


class TestPlanAndExecuteSafeCommand:
    async def test_safe_command_is_planned_and_executed(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(
            result=AgentLoopResult(text="Found 10 destinations.", iterations=3)
        )
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("search for cats", confidence=0.9)

        assert planner.calls[0][0] == "search for cats"
        assert agent_loop.calls[0][0] == "search for cats"
        assert agent_loop.calls[0][2] == "sess-1"
        assert session.state == ConversationState.IDLE

    async def test_planner_disabled_falls_back_to_single_turn(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="unused"))
        session = _make_session(
            bus, security, memory, audit, planner, agent_loop, planner_enabled=False
        )
        message = make_message([TextBlock(type="text", text="Direct answer.")], "end_turn")
        session._claude._client.messages.stream = RecordingFakeStreamFactory(message)

        await session.handle_wake()
        await session.handle_transcription("what's 2+2", confidence=0.9)

        assert planner.calls == []  # planner never invoked
        assert agent_loop.calls == []  # agent loop never invoked
        assert session.state == ConversationState.IDLE


class TestPlannerClarification:
    async def test_needs_clarification_asks_and_waits(self, bus, security, memory, audit):
        plan = Plan(
            intent="change wallpaper",
            needs_clarification=True,
            clarification_question="Which category — nature, anime, or cyberpunk?",
        )
        planner = _FakePlanner(plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="unused"))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("change my wallpaper", confidence=0.9)

        assert session.state == ConversationState.WAITING_FOR_RESPONSE
        assert agent_loop.calls == []  # never reached execution


class TestAgentLoopClarification:
    async def test_agent_loop_question_triggers_clarification_wait(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(
            result=AgentLoopResult(
                text="Which of these three results should I focus on?",
                needs_clarification=True,
                clarification_question="Which of these three results should I focus on?",
            )
        )
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("search for something ambiguous", confidence=0.9)

        assert session.state == ConversationState.WAITING_FOR_RESPONSE


class TestCommandLevelApproval:
    """The coarse NL-text pre-check (classify_action) still gates obviously
    dangerous phrasing BEFORE planning even starts — independent of, and in
    addition to, AgentLoop's own per-tool-call gating."""

    async def test_sensitive_command_asks_for_approval_before_planning(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        command = "please modify the service configuration"
        await session.handle_wake()
        await session.handle_transcription(command, confidence=0.9)

        assert session.state == ConversationState.WAITING_FOR_RESPONSE
        assert planner.calls == []  # not planned until approved

    async def test_approval_granted_then_plans_and_executes(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        command = "please modify the service configuration"
        await session.handle_wake()
        await session.handle_transcription(command, confidence=0.9)
        await session.handle_transcription("approve", confidence=0.9)

        assert len(planner.calls) == 1
        assert session.state == ConversationState.IDLE

    async def test_approval_denied_cancels_without_planning(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        command = "please modify the service configuration"
        await session.handle_wake()
        await session.handle_transcription(command, confidence=0.9)
        await session.handle_transcription("no", confidence=0.9)

        assert planner.calls == []
        assert session.state == ConversationState.IDLE


class TestMidLoopToolApprovalRouting:
    """The critical new branch: a mid-loop tool-call approval must NOT
    re-trigger _execute_pending_task (which would start a second, duplicate
    command run on top of the still-running AgentLoop)."""

    async def test_is_tool_call_approval_does_not_rerun_the_command(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        # Simulate AgentLoop having already set a tool-call-flagged pending
        # approval (as AgentLoop._gate_tool_call does) directly on the
        # context, bypassing the command-level flow entirely.
        approval_id = await security.require_tool_approval(
            "browser.submit_form(...)", RiskLevel.SENSITIVE
        )
        session._context.set_pending_approval(
            approval_id=approval_id,
            action="browser.submit_form(...)",
            risk_level="SENSITIVE",
            is_tool_call=True,
        )
        session._state_machine.transition(ConversationState.WAKE_DETECTED)
        session._state_machine.transition(ConversationState.LISTENING)
        session._state_machine.transition(ConversationState.TRANSCRIBING)
        session._state_machine.transition(ConversationState.UNDERSTANDING)
        session._state_machine.transition(ConversationState.PLANNING)
        session._state_machine.transition(ConversationState.EXECUTING)
        session._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)

        await session.handle_transcription("approve", confidence=0.9)

        # Resolved and cleared, but nothing about "Approved, proceeding" was
        # spoken and _execute_pending_task was never triggered (agent_loop.run
        # is never called from THIS path — the real caller is the already-
        # running AgentLoop iteration itself, not simulated here).
        assert session._context.pending_approval is None
        assert agent_loop.calls == []

    async def test_pause_and_resume_hooks_drive_state_machine(
        self, bus, security, memory, audit, no_op_plan
    ):
        """SessionManager._execute_plan wires on_pause_for_approval/on_resume
        to WAITING_FOR_RESPONSE/EXECUTING. Verify by having the fake AgentLoop
        invoke those hooks itself and inspecting state at each point."""
        planner = _FakePlanner(no_op_plan)
        observed = {}

        class _PausingFakeAgentLoop:
            async def run(
                self, command, plan, context, session_id,
                on_pause_for_approval=None, on_resume=None,
            ):
                await on_pause_for_approval("aid-1", "some tool call", "SENSITIVE")
                observed["during_pause"] = session.state
                await on_resume()
                observed["after_resume"] = session.state
                return AgentLoopResult(text="Finished after approval.")

        agent_loop = _PausingFakeAgentLoop()
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("do the sensitive browser thing", confidence=0.9)

        assert observed["during_pause"] == ConversationState.WAITING_FOR_RESPONSE
        assert observed["after_resume"] == ConversationState.EXECUTING
        assert session.state == ConversationState.IDLE


class TestAgentLoopErrorHandling:
    async def test_agent_loop_exception_speaks_error_and_resets_to_idle(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(raises=RuntimeError("browser crashed"))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("search for something", confidence=0.9)

        assert session.state == ConversationState.IDLE


class TestPlannerErrorHandling:
    async def test_planner_exception_speaks_error_and_resets_to_idle(
        self, bus, security, memory, audit
    ):
        planner = _FakePlanner(raises=RuntimeError("rate limited"))
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="unused"))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("search for something", confidence=0.9)

        assert session.state == ConversationState.IDLE


class TestEndToEndWithRealPlannerAndAgentLoop:
    """One true integration test: real Planner + real AgentLoop + a faked
    Claude SDK stream, wired through main.py's actual construction pattern —
    catches signature/wiring mistakes the lightweight fakes above can't."""

    async def test_full_voice_turn_with_real_agentic_core(
        self, bus, security, memory, audit, tmp_path
    ):
        from raw.agents.supervisor.planner import PLANNER_TOOL_NAME, Planner

        adapter = make_wired_adapter()
        registry = ToolRegistry()
        real_agent_loop = AgentLoop(
            claude_adapter=adapter,
            tool_registry=registry,
            security=security,
            audit=audit,
            event_bus=bus,
            max_iterations=5,
        )
        real_planner = Planner(adapter)

        session = SessionManager(
            session_id="sess-e2e",
            event_bus=bus,
            claude_adapter=adapter,
            security=security,
            memory=memory,
            audit=audit,
            planner=real_planner,
            agent_loop=real_agent_loop,
            workspace_path=None,
            timeout_seconds=30,
            long_task_threshold=1000,
            progress_interval=1000,
            confidence_threshold=0.65,
            max_retries=3,
            planner_enabled=True,
        )

        plan_tool_use = ToolUseBlock(
            type="tool_use",
            id="toolu_plan",
            name=PLANNER_TOOL_NAME,
            input={
                "intent": "Research top destinations in Japan",
                "steps": [{"description": "search", "tool": "browser"}],
                "needs_clarification": False,
                "requires_browser": True,
                "requires_network": True,
            },
        )
        final_answer = make_message(
            [TextBlock(type="text", text="Here are the top 10 destinations in Japan.")], "end_turn"
        )
        # Planner's forced tool call is a SEPARATE stream() call from
        # AgentLoop's; both share the same adapter/client, so a sequenced
        # factory covering both calls (plan, then final answer) works since
        # neither test path here triggers a tool_use inside AgentLoop itself.
        adapter._client.messages.stream = SequencedFakeStreamFactory(
            [make_message([plan_tool_use], "tool_use"), final_answer]
        )

        await session.handle_wake()
        await session.handle_transcription(
            "search for the top 10 places to visit in Japan", confidence=0.9
        )

        assert session.state == ConversationState.IDLE
        assert session._context.turns[-1].content == "Here are the top 10 destinations in Japan."


class TestStopButton:
    """SessionManager.stop() — backs the UI's Stop button (and, later, a
    voice "stop" phrase). Interrupts an in-flight turn via Task cancellation,
    or resets state directly when RAW is only waiting on a command-level
    approval reply with nothing actively running."""

    @staticmethod
    async def _wait_until(predicate, timeout: float = 2.0) -> None:
        elapsed = 0.0
        while not predicate():
            if elapsed >= timeout:
                raise AssertionError(f"condition not met within {timeout}s")
            await asyncio.sleep(0.01)
            elapsed += 0.01

    async def test_stop_when_idle_returns_false(self, session):
        assert await session.stop() is False

    async def test_stop_cancels_in_flight_turn_and_resets_to_idle(
        self, bus, security, memory, audit, no_op_plan
    ):
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        turn = asyncio.create_task(
            session.handle_transcription("search for cats", confidence=0.9)
        )
        await self._wait_until(lambda: bool(planner.calls))  # blocked inside plan()

        stopped = await session.stop()
        assert stopped is True

        await asyncio.wait_for(turn, timeout=2.0)  # handle_transcription itself never raises
        assert session.state == ConversationState.IDLE
        assert not session._turn_lock.locked()

        release.set()  # let the slow planner's own await resolve, nothing left hanging

    async def test_stop_speaks_an_acknowledgement(
        self, bus, security, memory, audit, no_op_plan
    ):
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)
        spoken = []

        async def capture(event: Event) -> None:
            spoken.append(event.payload.get("text", ""))

        bus.subscribe(EventType.TTS_SPEAK_REQUEST, capture)

        await session.handle_wake()
        turn = asyncio.create_task(
            session.handle_transcription("search for cats", confidence=0.9)
        )
        await self._wait_until(lambda: bool(planner.calls))

        await session.stop()
        await asyncio.wait_for(turn, timeout=2.0)
        release.set()

        assert any("stopped" in s.lower() for s in spoken)

    async def test_stop_clears_active_plan_and_notifies_ui_of_the_interruption(
        self, bus, security, memory, audit, no_op_plan
    ):
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)
        failed_events = []

        async def capture(event: Event) -> None:
            failed_events.append(event.payload)

        bus.subscribe(EventType.EXECUTION_FAILED, capture)

        await session.handle_wake()
        turn = asyncio.create_task(
            session.handle_transcription("search for cats", confidence=0.9)
        )
        await self._wait_until(lambda: bool(planner.calls))
        session._context.set_plan(no_op_plan)  # simulate a plan already resolved

        await session.stop()
        await asyncio.wait_for(turn, timeout=2.0)
        release.set()
        await self._wait_until(lambda: bool(failed_events))

        assert session._context.plan is None
        assert failed_events[0]["reason"] == "Interrupted by user"

    async def test_stop_with_pending_command_level_approval_resets_to_idle(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        command = "please modify the service configuration"
        await session.handle_wake()
        await session.handle_transcription(command, confidence=0.9)
        assert session.state == ConversationState.WAITING_FOR_RESPONSE

        stopped = await session.stop()

        assert stopped is True
        assert session.state == ConversationState.IDLE
        assert session._context.pending_approval is None

    async def test_stop_after_turn_completes_returns_false(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("search for cats", confidence=0.9)
        assert session.state == ConversationState.IDLE

        assert await session.stop() is False

    async def test_stop_allows_a_fresh_command_right_after(
        self, bus, security, memory, audit, no_op_plan
    ):
        """The turn lock must be released by a cancelled turn so a new
        command can be issued immediately after stopping."""
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        turn = asyncio.create_task(
            session.handle_transcription("first command", confidence=0.9)
        )
        await self._wait_until(lambda: bool(planner.calls))
        await session.stop()
        await asyncio.wait_for(turn, timeout=2.0)
        release.set()

        await session.handle_text_command("second command")

        assert planner.calls == ["first command", "second command"]
        assert session.state == ConversationState.IDLE


class TestConcurrentEntryPointsDoNotRaceOnSharedState:
    """Regression: found via a real live run where a voice command was still
    awaiting a slow Planner/Claude call when a second command arrived (a UI
    chat submission overlapping with an in-flight voice turn) — both call
    into SessionManager with no mutual exclusion, so the second command's
    state transitions interleaved with the first's and raised
    InvalidTransitionError. Root cause: handle_transcription/
    handle_text_command have no lock between them; each awaits real I/O
    (DB writes, TTS, the Planner/Claude call itself), so a second entry can
    freely interleave and mutate the same StateMachine/ConversationContext."""

    @staticmethod
    async def _wait_until(predicate, timeout: float = 2.0) -> None:
        elapsed = 0.0
        while not predicate():
            if elapsed >= timeout:
                raise AssertionError(f"condition not met within {timeout}s")
            await asyncio.sleep(0.01)
            elapsed += 0.01

    async def test_second_command_while_first_is_planning_is_rejected_not_processed(
        self, bus, security, memory, audit, no_op_plan
    ):
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        first = asyncio.create_task(
            session.handle_transcription("first command", confidence=0.9)
        )
        # Let the first call run until it's blocked deep inside Planner.plan()
        # (past several real awaits: DB writes, audit log, etc.)
        await self._wait_until(lambda: bool(planner.calls))
        assert planner.calls == ["first command"]  # confirms it's now blocked in plan()

        # A second command arrives from a different entry point (simulating
        # the UI) while the first is still in flight. Also run as a task: if
        # the race is NOT fixed, this second call reaches the same slow
        # planner and would otherwise block on `release` right alongside the
        # first, deadlocking a direct `await` here.
        second = asyncio.create_task(session.handle_text_command("second command"))
        await asyncio.wait_for(second, timeout=2.0)

        release.set()
        await asyncio.wait_for(first, timeout=2.0)

        assert planner.calls == ["first command"]  # second was never planned
        assert session.state == ConversationState.IDLE

    async def test_second_command_gets_a_busy_notice_not_silence(
        self, bus, security, memory, audit, no_op_plan
    ):
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        notices = []

        async def capture_tts(event: Event) -> None:
            notices.append(event.payload.get("text", ""))

        bus.subscribe(EventType.TTS_SPEAK_REQUEST, capture_tts)

        await session.handle_wake()
        first = asyncio.create_task(
            session.handle_transcription("first command", confidence=0.9)
        )
        await self._wait_until(lambda: bool(planner.calls))

        second = asyncio.create_task(session.handle_text_command("second command"))
        await asyncio.wait_for(second, timeout=2.0)
        release.set()
        await asyncio.wait_for(first, timeout=2.0)

        assert any("still working" in n.lower() or "busy" in n.lower() for n in notices)

    async def test_first_command_completes_normally_despite_overlap(
        self, bus, security, memory, audit, no_op_plan
    ):
        release = asyncio.Event()
        planner = _SlowFakePlanner(no_op_plan, release)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="First done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        first = asyncio.create_task(
            session.handle_transcription("first command", confidence=0.9)
        )
        await self._wait_until(lambda: bool(planner.calls))

        second = asyncio.create_task(session.handle_text_command("second command"))
        await asyncio.wait_for(second, timeout=2.0)  # rejected while busy
        release.set()
        await asyncio.wait_for(first, timeout=2.0)

        assert agent_loop.calls[0][0] == "first command"
        assert session._context.turns[-1].content == "First done."
        assert session.state == ConversationState.IDLE

    async def test_second_command_is_accepted_once_first_finishes(
        self, bus, security, memory, audit, no_op_plan
    ):
        planner = _FakePlanner(no_op_plan)
        agent_loop = _FakeAgentLoop(result=AgentLoopResult(text="Done."))
        session = _make_session(bus, security, memory, audit, planner, agent_loop)

        await session.handle_wake()
        await session.handle_transcription("first command", confidence=0.9)
        await session.handle_text_command("second command")

        assert [c[0] for c in planner.calls] == ["first command", "second command"]
        assert session.state == ConversationState.IDLE
