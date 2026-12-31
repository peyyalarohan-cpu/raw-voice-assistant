"""
RAW Agent Loop — the Agentic Core's observe -> think -> act cycle.

Drives ClaudeAdapter.stream_with_tools() turn by turn against a Plan's intent.
Every tool call Claude requests is gated through SecurityPolicy's per-tool
risk classification (on the REAL resolved arguments, not the coarse NL
command text) before it ever executes: SAFE calls run immediately, anything
else pauses the loop and waits for a voice/UI approval via
SecurityPolicy.wait_for_tool_approval — which blocks this coroutine without
polling, since resolution happens from a separate call path
(SessionManager._handle_approval_response) once the user responds.

The SDK cannot pause mid-turn for a human approval, so this loop — not
stream_with_tools() — owns the observe/think/act iteration.
"""
from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from raw.agents.claude_adapter.claude_adapter import ClaudeAdapter, is_question
from raw.agents.supervisor.models import Plan
from raw.audit.audit_logger import AuditLogger, AuditResult
from raw.conversation.context.conversation_context import ConversationContext
from raw.core.lifecycle.event_bus import Event, EventBus, EventType
from raw.security.approvals.approval_manager import ApprovalExpiredError
from raw.security.permissions.classifier import RiskLevel
from raw.security.policies.security_policy import SecurityPolicy
from raw.tools.registry.tool_registry import ToolRegistry

logger = logging.getLogger(__name__)

# Callback hooks SessionManager provides so AgentLoop can drive the
# conversation's state machine (EXECUTING <-> WAITING_FOR_RESPONSE) around a
# mid-loop approval pause, without AgentLoop needing to know about
# ConversationState itself.
PauseHook = Callable[[str, str, str], Awaitable[None]]  # (approval_id, description, risk)
ResumeHook = Callable[[], Awaitable[None]]

# Observations are truncated before being spoken/displayed/fed back to Claude
# so one runaway tool result (e.g. a full webpage dump) can't blow the
# context budget or the TTS queue.
_MAX_OBSERVATION_CHARS = 4000


@dataclass
class AgentLoopResult:
    text: str
    needs_clarification: bool = False
    clarification_question: str | None = None
    iterations: int = 0


class AgentLoop:
    """Runs one command's full tool-use loop to completion (or a bound)."""

    def __init__(
        self,
        claude_adapter: ClaudeAdapter,
        tool_registry: ToolRegistry,
        security: SecurityPolicy,
        audit: AuditLogger,
        event_bus: EventBus,
        max_iterations: int = 15,
    ) -> None:
        self._claude = claude_adapter
        self._tools = tool_registry
        self._security = security
        self._audit = audit
        self._bus = event_bus
        self._max_iterations = max_iterations

    async def run(
        self,
        command: str,
        plan: Plan,
        context: ConversationContext,
        session_id: str,
        on_pause_for_approval: PauseHook | None = None,
        on_resume: ResumeHook | None = None,
    ) -> AgentLoopResult:
        messages: list[dict[str, Any]] = context.recent_turns(10) + [
            {"role": "user", "content": command}
        ]
        tool_schemas = self._tools.schemas()

        await self._bus.publish(
            Event(
                type=EventType.EXECUTION_STARTED,
                payload={"intent": plan.intent, "step_count": len(plan.steps)},
                source="agent_loop",
            )
        )

        for iteration in range(1, self._max_iterations + 1):
            turn = await self._claude.stream_with_tools(
                messages=messages, tools=tool_schemas, caller="agent_loop"
            )

            if not turn.tool_uses:
                needs_clarification = is_question(turn.text)
                await self._bus.publish(
                    Event(
                        type=EventType.EXECUTION_COMPLETE,
                        payload={"text": turn.text, "iterations": iteration},
                        source="agent_loop",
                    )
                )
                return AgentLoopResult(
                    text=turn.text,
                    needs_clarification=needs_clarification,
                    clarification_question=turn.text if needs_clarification else None,
                    iterations=iteration,
                )

            messages.append({"role": "assistant", "content": turn.content_blocks})

            tool_results = []
            for tool_use in turn.tool_uses:
                content, is_error = await self._handle_tool_use(
                    tool_use, context, session_id, on_pause_for_approval, on_resume
                )
                truncated = content[:_MAX_OBSERVATION_CHARS]
                tool_results.append(
                    {"tool_use_id": tool_use.id, "content": truncated, "is_error": is_error}
                )
                context.record_observation(truncated)
                await self._bus.publish(
                    Event(
                        type=EventType.EXECUTION_PROGRESS,
                        payload={"tool": tool_use.name, "result": truncated[:200]},
                        source="agent_loop",
                    )
                )

            messages.append(self._claude.build_tool_result_message(tool_results))

        # Exhausted max_iterations without a natural stop — degrade to a
        # partial summary rather than hang the conversation forever.
        await self._bus.publish(
            Event(
                type=EventType.EXECUTION_FAILED,
                payload={"reason": "max_iterations_exceeded"},
                source="agent_loop",
            )
        )
        summary = "; ".join(context.observations[-3:]) or "no progress was recorded"
        return AgentLoopResult(
            text=(
                "I wasn't able to finish within my step limit. "
                f"Here's what I found so far: {summary}"
            ),
            iterations=self._max_iterations,
        )

    async def _handle_tool_use(
        self,
        tool_use: Any,
        context: ConversationContext,
        session_id: str,
        on_pause_for_approval: PauseHook | None,
        on_resume: ResumeHook | None,
    ) -> tuple[str, bool]:
        """Classify, gate, execute, and audit one tool call. Returns
        (tool_result_content, is_error) — never raises, so one bad tool call
        can't crash the whole conversation turn."""
        try:
            tool = self._tools.get(tool_use.name)
        except KeyError:
            message = f"Unknown tool '{tool_use.name}'."
            await self._audit.log(
                user_command=message,
                tool=tool_use.name,
                risk_level=RiskLevel.SAFE.value,
                approval_status="not_required",
                result=AuditResult.FAILURE,
                failure_reason=message,
                session_id=session_id,
            )
            return message, True

        risk = self._security.classify_tool_call(tool, **tool_use.input)
        masked_args = self._mask_args(tool_use.input)
        description = self._security.sanitize_for_log(self._describe_tool_call(tool_use))

        if risk != RiskLevel.SAFE:
            granted = await self._gate_tool_call(
                description, risk, context, on_pause_for_approval, on_resume
            )
            if not granted:
                await self._audit.log(
                    user_command=description,
                    tool=tool_use.name,
                    risk_level=risk.value,
                    approval_status="denied",
                    result=AuditResult.DENIED,
                    tool_args=masked_args,
                    session_id=session_id,
                )
                return "User denied this action.", True

        try:
            result = await tool.execute(**tool_use.input)
        except Exception as exc:  # noqa: BLE001 - one bad tool must not crash the loop
            await self._audit.log(
                user_command=description,
                tool=tool_use.name,
                risk_level=risk.value,
                approval_status=("granted" if risk != RiskLevel.SAFE else "not_required"),
                result=AuditResult.FAILURE,
                failure_reason=str(exc),
                tool_args=masked_args,
                session_id=session_id,
            )
            return f"Tool execution failed: {exc}", True

        await self._audit.log(
            user_command=description,
            tool=tool_use.name,
            risk_level=risk.value,
            approval_status=("granted" if risk != RiskLevel.SAFE else "not_required"),
            result=AuditResult.SUCCESS if result.success else AuditResult.FAILURE,
            failure_reason=result.error,
            tool_args=masked_args,
            session_id=session_id,
        )
        if result.success:
            return str(result.output), False
        return result.error or "Tool reported failure.", True

    async def _gate_tool_call(
        self,
        description: str,
        risk: RiskLevel,
        context: ConversationContext,
        on_pause_for_approval: PauseHook | None,
        on_resume: ResumeHook | None,
    ) -> bool:
        approval_id = await self._security.require_tool_approval(description, risk)
        context.set_pending_approval(
            approval_id=approval_id, action=description, risk_level=risk.value, is_tool_call=True
        )
        prompt = self._security.tool_approval_prompt(description, risk)
        await self._bus.publish(
            Event(
                type=EventType.APPROVAL_NEEDED,
                payload={
                    "approval_id": approval_id,
                    "prompt": prompt,
                    "risk": risk.value,
                    "description": description,
                },
                source="agent_loop",
            )
        )

        if on_pause_for_approval:
            await on_pause_for_approval(approval_id, description, risk.value)

        try:
            granted = await self._security.wait_for_tool_approval(approval_id)
        except ApprovalExpiredError:
            granted = False
        finally:
            context.clear_pending_approval()
            if on_resume:
                await on_resume()

        return granted

    def _mask_args(self, args: dict[str, Any]) -> dict[str, Any]:
        return {
            k: (self._security.sanitize_for_log(v) if isinstance(v, str) else v)
            for k, v in args.items()
        }

    @staticmethod
    def _describe_tool_call(tool_use: Any) -> str:
        args_preview = ", ".join(f"{k}={v!r}" for k, v in tool_use.input.items())
        return f"{tool_use.name}({args_preview})"
