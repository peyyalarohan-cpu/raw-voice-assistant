"""
RAW Session Manager — orchestrates a full voice conversation session.
Bridges the state machine, context, security, memory, Claude adapter, and voice engines.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Coroutine
from typing import Any, Optional

from raw.agents.agent_loop.agent_loop import AgentLoop
from raw.agents.claude_adapter.claude_adapter import ClaudeAdapter
from raw.agents.supervisor.models import Plan
from raw.agents.supervisor.planner import Planner
from raw.audit.audit_logger import AuditLogger, AuditResult
from raw.conversation.context.conversation_context import ConversationContext
from raw.conversation.state_machine.states import ConversationState, StateMachine
from raw.core.lifecycle.event_bus import Event, EventBus, EventType
from raw.memory.conversation_history.history_manager import MemoryManager
from raw.security.approvals.approval_manager import ApprovalExpiredError
from raw.security.permissions.classifier import RiskLevel
from raw.security.policies.security_policy import SecurityPolicy

logger = logging.getLogger(__name__)

PROGRESS_MESSAGES = [
    "Still working on it.",
    "Processing your request.",
    "Almost there.",
    "Continuing analysis.",
]

AFFIRMATIVE_RESPONSES = {"yes", "yeah", "yep", "correct", "that's right", "confirmed", "do it"}


class SessionManager:
    """
    Main conversation orchestrator for a single RAW session.
    Manages the full lifecycle of a voice interaction from wake word to completion.
    """

    def __init__(
        self,
        session_id: str,
        event_bus: EventBus,
        claude_adapter: ClaudeAdapter,
        security: SecurityPolicy,
        memory: MemoryManager,
        audit: AuditLogger,
        planner: Planner,
        agent_loop: AgentLoop,
        workspace_path: Optional[str] = None,
        timeout_seconds: int = 30,
        long_task_threshold: int = 15,
        progress_interval: int = 10,
        confidence_threshold: float = 0.65,
        max_retries: int = 3,
        planner_enabled: bool = True,
    ) -> None:
        self.session_id = session_id
        self._bus = event_bus
        self._claude = claude_adapter
        self._security = security
        self._memory = memory
        self._audit = audit
        self._planner = planner
        self._agent_loop = agent_loop
        self._timeout = timeout_seconds
        self._long_task_threshold = long_task_threshold
        self._progress_interval = progress_interval
        self._confidence_threshold = confidence_threshold
        self._max_retries = max_retries
        self._planner_enabled = planner_enabled
        self._low_conf_attempts = 0

        self._state_machine = StateMachine()
        self._context = ConversationContext(session_id, workspace_path)
        self._state_machine.on_transition(self._on_state_change)

        self._tts_idle = asyncio.Event()
        self._tts_idle.set()
        self._bus.subscribe(EventType.TTS_SPEAK_COMPLETE, self._on_tts_complete)

        # The currently in-flight turn (set by _run_turn) and its progress-
        # message task, if any — stop() cancels these to implement the UI's
        # Stop button (see stop()/_run_turn below).
        self._active_task: asyncio.Task[None] | None = None
        self._progress_task: asyncio.Task[None] | None = None

        # Serializes the two independent, uncoordinated entry points that can
        # each drive a full "turn" (voice via handle_transcription, UI/text
        # via handle_text_command) — without this, a slow in-flight turn
        # (e.g. awaiting the Planner's real Claude call) and a second command
        # arriving from the other input source both mutate the same
        # StateMachine/ConversationContext concurrently, corrupting state
        # (see TestConcurrentEntryPointsDoNotRaceOnSharedState).
        self._turn_lock = asyncio.Lock()

    # ── State helpers ──────────────────────────────────────────────────────────

    def _on_state_change(self, old: ConversationState, new: ConversationState) -> None:
        logger.info("State: %s → %s", old.value, new.value)
        asyncio.create_task(
            self._bus.publish(
                Event(
                    type=EventType.STATE_CHANGED,
                    payload={"from": old.value, "to": new.value},
                    source="session_manager",
                )
            )
        )

    async def _on_tts_complete(self, event: Event) -> None:
        self._tts_idle.set()

    async def _speak(self, text: str) -> None:
        safe_text = self._security.sanitize_for_speech(text)
        self._state_machine.transition(ConversationState.SPEAKING)
        self._tts_idle.clear()
        await self._bus.publish(
            Event(
                type=EventType.TTS_SPEAK_REQUEST,
                payload={"text": safe_text},
                source="session_manager",
            )
        )
        # Wait for the TTS engine to actually finish playing before returning,
        # so callers (and wake-word resumption) never race ahead of real audio
        # output. Bounded so a missed/dropped completion event can't hang RAW.
        try:
            await asyncio.wait_for(self._tts_idle.wait(), timeout=30.0)
        except TimeoutError:
            logger.warning("Timed out waiting for TTS completion — proceeding anyway")
        self._context.add_turn("assistant", safe_text)
        await self._memory.add_message(self.session_id, "assistant", safe_text)

    async def _notify_busy(self) -> None:
        """A turn is already in progress on the other entry point — tell the
        user rather than silently processing a second one against the same
        shared state. Deliberately bypasses _speak()/the state machine: we do
        NOT hold _turn_lock here, and the in-flight turn owns state right now.
        """
        text = self._security.sanitize_for_speech(
            "I'm still working on your last request — one moment, please."
        )
        await self._bus.publish(
            Event(
                type=EventType.TTS_SPEAK_REQUEST,
                payload={"text": text},
                source="session_manager",
            )
        )

    # ── Main flow ──────────────────────────────────────────────────────────────

    async def handle_wake(self) -> None:
        """Called when wake word is detected.

        Greet first, then listen for the command. A wake word that arrives while
        a previous interaction is still mid-flow restarts cleanly instead of
        raising InvalidTransitionError (which would otherwise flood the detector
        loop every time the wake word re-fires).
        """
        if self._state_machine.state is not ConversationState.IDLE:
            logger.debug(
                "Wake during %s — restarting interaction",
                self._state_machine.state.value,
            )
            self._state_machine.reset()
            self._context.clear_pending_approval()
            self._context.clear_pending_clarification()
            self._context.clear_pending_low_confidence()

        self._low_conf_attempts = 0
        self._state_machine.transition(ConversationState.WAKE_DETECTED)
        await self._speak("How can I help?")
        self._state_machine.transition(ConversationState.LISTENING)

    async def cancel_listening(self) -> None:
        """Return to IDLE when no command was heard, re-arming the wake word."""
        if self._state_machine.state in (
            ConversationState.LISTENING,
            ConversationState.WAITING_FOR_RESPONSE,
        ):
            self._state_machine.transition(ConversationState.IDLE)

    async def handle_text_command(self, text: str) -> None:
        """
        Entry point for a typed (non-voice) command or reply — the UI chat box.

        Unlike handle_wake(), this skips the spoken "How can I help?" greeting
        (the user already typed their full input directly), but still legally
        walks the state machine through WAKE_DETECTED -> LISTENING first so the
        same _process_transcription() logic handle_transcription() uses
        applies unchanged. Guarded by _turn_lock — see handle_transcription.
        """
        if self._turn_lock.locked():
            await self._notify_busy()
            return
        async with self._turn_lock:
            state = self._state_machine.state
            if state not in (ConversationState.LISTENING, ConversationState.WAITING_FOR_RESPONSE):
                if state is not ConversationState.IDLE:
                    logger.debug(
                        "Text command during %s — restarting interaction", state.value
                    )
                    self._state_machine.reset()
                    self._context.clear_pending_approval()
                    self._context.clear_pending_clarification()
                    self._context.clear_pending_low_confidence()
                self._low_conf_attempts = 0
                self._state_machine.transition(ConversationState.WAKE_DETECTED)
                self._state_machine.transition(ConversationState.LISTENING)

            await self._run_turn(self._process_transcription(text, confidence=1.0))

    async def handle_transcription(self, text: str, confidence: float) -> None:
        """
        Called when STT produces a transcription (voice entry point).

        Guarded by _turn_lock, shared with handle_text_command: if a turn is
        already in progress on either entry point, this one is rejected with
        a spoken notice rather than left to race the shared state machine.
        """
        if self._turn_lock.locked():
            await self._notify_busy()
            return
        async with self._turn_lock:
            await self._run_turn(self._process_transcription(text, confidence))

    async def _run_turn(self, turn: Coroutine[Any, Any, None]) -> None:
        """Run one conversation turn as its own cancellable asyncio Task.

        Both entry points above call into this instead of awaiting the
        turn's logic directly. That indirection is what makes the Stop
        button (stop(), below) safe: cancelling the turn's own Task raises
        CancelledError only at whatever await point *this* turn happens to
        be suspended at (a Claude call, a tool execute(), the TTS wait),
        without tearing down whatever *caller* is awaiting handle_transcription
        — e.g. the always-on wake-word detection loop, which runs on_wake
        (and therefore this call) inline on its own persistent background
        task. Cancelling that task directly would kill wake-word detection
        for good, not just the one turn.
        """
        task = asyncio.ensure_future(turn)
        self._active_task = task
        try:
            await task
        except asyncio.CancelledError:
            logger.info("Turn interrupted by stop request")
            self._handle_stop_cleanup()
        finally:
            if self._active_task is task:
                self._active_task = None

    async def stop(self) -> bool:
        """Interrupt whatever RAW is currently doing — planning, executing a
        tool, speaking, or waiting on a command-level approval — and return
        to IDLE. Returns True if there was something in-flight to stop,
        False if RAW was already idle.

        Currently wired to the UI's Stop button (see main.py); a voice
        "stop"/"cancel" phrase can call this same method unchanged once one
        is wired up.

        Best-effort: a tool call already mid-flight when cancelled is not
        rolled back (most tools don't support it — see BaseTool.rollback).
        """
        task = self._active_task
        if task is not None and not task.done():
            task.cancel()
            await self._notify_stopped()
            return True

        if (
            self._context.pending_approval is not None
            or self._state_machine.state != ConversationState.IDLE
        ):
            self._handle_stop_cleanup()
            await self._notify_stopped()
            return True

        return False

    def _handle_stop_cleanup(self) -> None:
        """Best-effort reset after a turn is cancelled or a stop request
        arrives with no active task (e.g. RAW is only waiting on a
        command-level approval reply): clear any pending approval/
        clarification state and force the state machine back to IDLE."""
        if self._progress_task is not None and not self._progress_task.done():
            self._progress_task.cancel()
        had_plan = self._context.plan is not None
        self._context.clear_pending_approval()
        self._context.clear_pending_clarification()
        self._context.clear_pending_low_confidence()
        self._context.clear_plan()
        self._context.current_task = None
        self._state_machine.reset()
        if had_plan:
            # Resolve the UI's live plan card instead of leaving it stuck on
            # "Working…" forever — same event AgentLoop publishes on a real
            # failure, so the browser's existing handler needs no changes.
            asyncio.create_task(
                self._bus.publish(
                    Event(
                        type=EventType.EXECUTION_FAILED,
                        payload={"reason": "Interrupted by user"},
                        source="session_manager",
                    )
                )
            )

    async def _notify_stopped(self) -> None:
        """Acknowledge a stop request. Bypasses _speak()/the state machine —
        same rationale as _notify_busy(): by the time this runs the state
        machine may already be forced to IDLE, which cannot legally
        transition to SPEAKING."""
        text = self._security.sanitize_for_speech("Stopped.")
        await self._bus.publish(
            Event(
                type=EventType.TTS_SPEAK_REQUEST,
                payload={"text": text},
                source="session_manager",
            )
        )

    async def _process_transcription(self, text: str, confidence: float) -> None:
        """The actual transcription-handling logic. Always runs with
        _turn_lock held by whichever public entry point called it — never
        call this directly."""
        self._state_machine.transition(ConversationState.TRANSCRIBING)

        # A pending low-confidence guess takes priority: this transcription is
        # the user's yes/no answer to "Did you mean: X?", not a fresh command.
        if self._context.pending_low_confidence_text is not None:
            await self._handle_low_confidence_response(text)
            return

        if confidence < self._confidence_threshold:
            self._low_conf_attempts += 1
            # Give up after too many low-confidence tries instead of looping
            # forever re-asking (and re-hearing our own prompt echo).
            if self._low_conf_attempts >= self._max_retries:
                self._low_conf_attempts = 0
                await self._speak("Sorry, I didn't catch that. Say Hey RAW to try again.")
                self._state_machine.transition(ConversationState.IDLE)
                return
            self._context.set_pending_low_confidence(text)
            await self._speak(
                f"I am not confident I understood correctly. Did you mean: {text}?"
            )
            self._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)
            return

        self._low_conf_attempts = 0
        self._state_machine.transition(ConversationState.UNDERSTANDING)
        self._context.add_turn("user", text)
        await self._memory.add_message(self.session_id, "user", text)
        await self._memory.record_command(text)

        # Check if this is a response to a pending approval
        if self._context.pending_approval:
            await self._handle_approval_response(text)
            return

        # Check if this is a response to a pending clarification
        if self._context.pending_clarification:
            self._context.clear_pending_clarification()

        await self._process_command(text)

    async def _handle_low_confidence_response(self, text: str) -> None:
        """Handle the user's yes/no answer to a prior "Did you mean: X?" prompt."""
        original = self._context.pending_low_confidence_text
        self._context.clear_pending_low_confidence()
        self._low_conf_attempts = 0

        if text.strip().lower().rstrip(".!?") not in AFFIRMATIVE_RESPONSES:
            await self._speak("Okay, cancelled. Say Hey RAW to try again.")
            self._state_machine.transition(ConversationState.IDLE)
            return

        self._state_machine.transition(ConversationState.UNDERSTANDING)
        self._context.add_turn("user", original)
        await self._memory.add_message(self.session_id, "user", original)
        await self._memory.record_command(original)
        await self._process_command(original)

    async def _handle_approval_response(self, text: str) -> None:
        ctx = self._context.pending_approval
        if ctx is None:
            return
        is_tool_call = ctx.is_tool_call

        try:
            granted = await self._security.process_approval_response(ctx.approval_id, text)
        except ApprovalExpiredError:
            self._context.clear_pending_approval()
            if is_tool_call:
                # A running AgentLoop iteration has its own wait_for_tool_approval
                # timeout keyed off the same expiry — it will independently
                # notice this and treat the call as denied. Nothing to do here.
                return
            await self._speak("Approval has expired. Please repeat your request.")
            self._state_machine.transition(ConversationState.IDLE)
            return

        await self._memory.record_approval(
            approval_id=ctx.approval_id,
            action=ctx.action,
            risk_level=ctx.risk_level,
            granted=granted,
            requested_at=ctx.requested_at,
        )
        self._context.clear_pending_approval()

        if is_tool_call:
            # A running AgentLoop iteration is already blocked in
            # wait_for_tool_approval() for this exact approval_id (see
            # AgentLoop._gate_tool_call) — it will notice `granted`, resume the
            # state machine itself via its on_resume hook, and continue the
            # loop. Re-running _execute_pending_task here would start a second,
            # duplicate command execution on top of the still-running loop.
            return

        if granted:
            await self._speak("Approved. Proceeding.")
            await self._execute_pending_task()
        else:
            await self._speak("Action cancelled.")
            await self._audit.log(
                user_command=ctx.action,
                risk_level=ctx.risk_level,
                approval_status="denied",
                result=AuditResult.DENIED,
                session_id=self.session_id,
            )
            self._state_machine.transition(ConversationState.IDLE)

    async def _process_command(self, command: str) -> None:
        """Classify the command and route to execution or approval.

        classify_action() is a coarse pre-plan check on the raw command text —
        it catches obviously dangerous phrasing (e.g. "rm -rf") before RAW
        spends a planning call on it. It is defense-in-depth, not a
        replacement for AgentLoop's per-tool-call gating: every individual
        tool call the plan resolves to is independently classified and gated
        again on its real arguments, regardless of this coarse check.
        """
        risk = self._security.classify_action(command)

        await self._audit.log(
            user_command=self._security.sanitize_for_log(command),
            workspace=self._context.workspace_path or "",
            risk_level=risk.value,
            approval_status="not_required" if risk == RiskLevel.SAFE else "pending",
            session_id=self.session_id,
        )

        if risk == RiskLevel.SAFE:
            await self._plan_and_execute(command)
        else:
            # Request approval for the whole command up front.
            approval_id = await self._security.require_approval(command)
            self._context.set_pending_approval(
                approval_id=approval_id,
                action=command,
                risk_level=risk.value,
            )
            self._context.current_task = command
            prompt = self._security.approval_prompt(command)
            await self._speak(prompt)
            self._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)

    async def _plan_and_execute(self, command: str) -> None:
        """Plan the command with the Planner, then drive the AgentLoop.

        Falls back to a single-turn Claude call (the pre-Agentic-Core path)
        when planning is disabled via config.
        """
        if not self._planner_enabled:
            await self._execute_command(command)
            return

        self._state_machine.transition(ConversationState.PLANNING)
        history = self._context.recent_turns(10)
        try:
            plan = await self._planner.plan(command, history=history)
        except Exception as e:
            error_msg = f"I encountered an error: {e}. Would you like me to try again?"
            await self._speak(error_msg)
            await self._audit.log(
                user_command=self._security.sanitize_for_log(command),
                result=AuditResult.FAILURE,
                failure_reason=str(e),
                session_id=self.session_id,
            )
            self._state_machine.transition(ConversationState.ERROR)
            self._state_machine.transition(ConversationState.IDLE)
            return

        if plan.needs_clarification:
            self._context.set_pending_clarification(plan.clarification_question or "")
            await self._speak(plan.clarification_question or "Could you clarify?")
            self._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)
            return

        self._context.set_plan(plan)
        await self._execute_plan(command, plan)

    async def _execute_plan(self, command: str, plan: Plan) -> None:
        """Drive the AgentLoop to completion for one planned command."""
        self._state_machine.transition(ConversationState.EXECUTING)

        # Emit speculative filler immediately
        await self._bus.publish(
            Event(
                type=EventType.TTS_SPEAK_REQUEST,
                payload={"text": "Got it.", "cached": True},
                source="session_manager",
            )
        )

        progress_task = asyncio.create_task(self._progress_updates())
        self._progress_task = progress_task

        async def on_pause_for_approval(
            approval_id: str, description: str, risk_level: str
        ) -> None:
            # AgentLoop is about to block on wait_for_tool_approval() for this
            # id — move the state machine so the next transcription (the
            # user's spoken response) legally routes through TRANSCRIBING.
            self._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)

        async def on_resume() -> None:
            self._state_machine.transition(ConversationState.EXECUTING)

        try:
            result = await self._agent_loop.run(
                command,
                plan,
                self._context,
                self.session_id,
                on_pause_for_approval=on_pause_for_approval,
                on_resume=on_resume,
            )

            if result.needs_clarification:
                progress_task.cancel()
                self._context.set_pending_clarification(result.clarification_question or "")
                await self._speak(result.clarification_question or "Could you clarify?")
                self._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)
                return

            progress_task.cancel()
            await self._speak(result.text)
            await self._audit.log(
                user_command=self._security.sanitize_for_log(command),
                workspace=self._context.workspace_path or "",
                tool="agent_loop",
                risk_level="SAFE",
                approval_status="not_required",
                result=AuditResult.SUCCESS,
                session_id=self.session_id,
            )
            self._context.clear_plan()
            self._state_machine.transition(ConversationState.COMPLETED)
            self._state_machine.transition(ConversationState.IDLE)

        except Exception as e:
            progress_task.cancel()
            error_msg = f"I encountered an error: {e}. Would you like me to try again?"
            await self._speak(error_msg)
            await self._audit.log(
                user_command=self._security.sanitize_for_log(command),
                result=AuditResult.FAILURE,
                failure_reason=str(e),
                session_id=self.session_id,
            )
            self._context.clear_plan()
            self._state_machine.transition(ConversationState.ERROR)
            self._state_machine.transition(ConversationState.IDLE)

    async def _execute_command(self, command: str) -> None:
        """Send command to Claude and stream response (single-turn, no tools).

        Used when planner_enabled is False — the pre-Agentic-Core behavior,
        kept as a fallback.
        """
        self._state_machine.transition(ConversationState.EXECUTING)

        # Emit speculative filler immediately
        await self._bus.publish(
            Event(
                type=EventType.TTS_SPEAK_REQUEST,
                payload={"text": "Got it.", "cached": True},
                source="session_manager",
            )
        )

        # Progress update task if execution takes long
        progress_task = asyncio.create_task(self._progress_updates())
        self._progress_task = progress_task

        try:
            history = self._context.recent_turns(10)
            response = await self._claude.send(command, conversation_history=history)

            if response.needs_clarification:
                progress_task.cancel()
                self._context.set_pending_clarification(response.clarification_question or "")
                await self._speak(response.clarification_question or "Could you clarify?")
                self._state_machine.transition(ConversationState.WAITING_FOR_RESPONSE)
                return

            progress_task.cancel()
            await self._speak(response.text)
            await self._audit.log(
                user_command=self._security.sanitize_for_log(command),
                workspace=self._context.workspace_path or "",
                tool="claude_adapter",
                risk_level="SAFE",
                approval_status="not_required",
                result=AuditResult.SUCCESS,
                session_id=self.session_id,
            )
            self._state_machine.transition(ConversationState.COMPLETED)
            self._state_machine.transition(ConversationState.IDLE)

        except Exception as e:
            progress_task.cancel()
            error_msg = f"I encountered an error: {e}. Would you like me to try again?"
            await self._speak(error_msg)
            await self._audit.log(
                user_command=self._security.sanitize_for_log(command),
                result=AuditResult.FAILURE,
                failure_reason=str(e),
                session_id=self.session_id,
            )
            self._state_machine.transition(ConversationState.ERROR)
            self._state_machine.transition(ConversationState.IDLE)

    async def _execute_pending_task(self) -> None:
        if self._context.current_task:
            task = self._context.current_task
            self._context.current_task = None
            await self._plan_and_execute(task)

    async def _progress_updates(self) -> None:
        """Speak progress messages for long-running tasks."""
        await asyncio.sleep(self._long_task_threshold)
        i = 0
        while True:
            msg = PROGRESS_MESSAGES[i % len(PROGRESS_MESSAGES)]
            await self._bus.publish(
                Event(
                    type=EventType.TTS_SPEAK_REQUEST,
                    payload={"text": msg},
                    source="session_manager",
                )
            )
            await asyncio.sleep(self._progress_interval)
            i += 1

    @property
    def state(self) -> ConversationState:
        return self._state_machine.state
