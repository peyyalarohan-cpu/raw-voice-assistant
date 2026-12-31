"""
RAW Claude Adapter.

Two-layer architecture (the key improvement):
  1. Anthropic Python SDK  → reasoning, conversation, streaming
  2. Claude Code CLI       → tool execution with --output-format json

The user never touches Claude Code directly.
RAW detects questions, speaks them, waits for answers, continues the loop.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, Optional

import anthropic

from raw.config.settings import ClaudeConfig, get_config, get_env_settings

logger = logging.getLogger(__name__)

# Shown when the SDK cannot resolve any credential (no API key, no login).
_NO_CREDENTIALS_HELP = (
    "No Claude credentials found. Set ANTHROPIC_API_KEY in your .env, or sign in "
    "with a Claude subscription by running `claude` or `ant auth login`. See SETUP.md."
)

# Patterns that indicate Claude is asking the user a question
_QUESTION_PATTERNS = [
    re.compile(r"\?$", re.MULTILINE),
    re.compile(
        r"(would you like|should i|do you want|shall i|can you|please (confirm|clarify|specify))",
        re.IGNORECASE,
    ),
    re.compile(r"(which|what|where|when|how|who)\b.+\?", re.IGNORECASE),
]


def is_question(text: str) -> bool:
    """
    Heuristic: does this response end with a question directed at the user?

    Shared by both send() (single-turn Q&A) and AgentLoop (which must notice
    when a tool-use turn's final answer is actually a clarifying question, so
    the session asks the user back instead of treating it as the finished
    result).
    """
    stripped = text.strip()
    if not stripped:
        return False
    # Check the last sentence only — an earlier rhetorical "?" shouldn't matter.
    sentences = re.split(r"(?<=[.!?])\s+", stripped)
    last = sentences[-1] if sentences else stripped
    return any(p.search(last) for p in _QUESTION_PATTERNS)

SYSTEM_PROMPT = """You are RAW, a professional voice-controlled AI developer assistant.
You help developers with coding tasks, code review, git operations, and workspace management.

Communication style:
- Speak in short, clear sentences suitable for text-to-speech
- No markdown formatting — responses will be spoken aloud
- When asking clarifying questions, ask only one question at a time
- Prefix questions with the question itself (no preamble)
- State what you're about to do before doing it
- Provide progress updates for long tasks

Security awareness:
- Never expose credentials, tokens, or secrets in responses
- Always confirm before destructive operations
- Classify actions by risk before executing
"""

# System prompt for the Agentic Core tool-use loop (stream_with_tools). This is
# a distinct prompt from SYSTEM_PROMPT above: the plain send() path produces a
# single spoken reply, while this path drives multi-step tool calls that
# AgentLoop observes and gates through per-tool risk classification — Claude
# is told to narrate and take one step at a time rather than optimize for a
# single TTS-friendly sentence.
AGENT_SYSTEM_PROMPT = """You are RAW's autonomous execution agent.
You have access to tools for interacting with the user's computer: files, git,
workspace search, and a web browser. Use them to accomplish the user's request.

Guidelines:
- Work step by step: call one tool, observe its result, then decide the next step.
- Briefly state what you're about to do before calling a tool.
- Never fabricate a tool result — only report what a tool actually returned.
- When you have enough information to fully answer, stop calling tools and give
  a final, complete answer.

Search and information requests:
- If the user asks you to search, look up, find, or get information from the
  web (e.g. "search for X", "find out about Y", "what's the latest on Z",
  "open chrome and search for..."), you MUST use the browser tool to actually
  navigate/search and read real results. Do not answer such a request from
  your own training knowledge alone, even if you already know a plausible
  answer — the user wants real, current results, not a guess.
- Once real content has actually been fetched by a tool call — in this turn or
  an earlier one in this conversation — you may freely use your own reasoning
  to analyze, summarize, compare, or reformat that content (e.g. "analyze
  that and give me a list") without searching again, unless the user asks
  about something new that hasn't been looked up yet.

Security awareness:
- Never expose credentials, tokens, or secrets in your output.
- Treat destructive or irreversible actions with extra care — the system will
  ask the user to approve anything risky before it runs.
"""


@dataclass
class ClaudeResponse:
    text: str
    needs_clarification: bool = False
    clarification_question: Optional[str] = None
    tool_calls: list[dict] = None  # type: ignore

    def __post_init__(self) -> None:
        if self.tool_calls is None:
            self.tool_calls = []


@dataclass
class ApiCallRecord:
    """Observed outcome of one real Anthropic API call, passed to the
    optional `on_api_call` hook (e.g. to feed the audit-log-backed activity
    page). Purely observational — must never affect what the caller of
    send()/stream_with_tools() actually sees."""

    source: str  # "send" | "stream_with_tools"
    model: str
    success: bool
    duration_ms: float
    error: Optional[str] = None
    caller: str = ""  # e.g. "planner" | "agent_loop" — disambiguates callers of stream_with_tools


@dataclass
class ToolUseRequest:
    """One tool call Claude asked for, extracted from a streamed turn."""

    id: str
    name: str
    input: dict[str, Any]


@dataclass
class AssistantTurn:
    """
    One turn of the agent tool-use loop.

    `content_blocks` holds the assistant content in the exact shape the
    Anthropic API expects to see it echoed back — the caller (AgentLoop)
    appends `{"role": "assistant", "content": content_blocks}` plus a
    tool-result message (see build_tool_result_message) to continue the
    conversation for the next iteration.
    """

    text: str
    tool_uses: list[ToolUseRequest]
    stop_reason: Optional[str]
    content_blocks: list[dict[str, Any]]


class ClaudeAdapter:
    """
    Adapter between RAW and Claude.
    - Uses Anthropic SDK for all conversation/reasoning
    - Delegates file/git execution to Claude Code CLI subprocess
    """

    def __init__(
        self,
        config: Optional[ClaudeConfig] = None,
        on_api_call: Optional[Callable[[ApiCallRecord], Awaitable[None]]] = None,
    ) -> None:
        self._cfg = config or get_config().claude
        # Empty string means "not set" — the SDK and the `claude` CLI then fall
        # back to the next credential in the chain (auth token, then a Claude
        # subscription / OAuth login or an on-disk profile).
        env = get_env_settings()
        self._api_key = env.anthropic_api_key.strip()
        self._auth_token = env.anthropic_auth_token.strip()
        self._client = self._build_client(self._api_key, self._auth_token)
        self._conversation_history: list[dict] = []
        self._on_api_call = on_api_call

    async def _report_api_call(
        self,
        source: str,
        model: str,
        start: float,
        error: Optional[BaseException],
        *,
        caller: str = "",
    ) -> None:
        """Invoke the on_api_call hook, if any. Never lets a failure in the
        hook itself propagate — this is a purely observational side effect,
        and must never replace or mask whatever exception (if any) is already
        on its way out of send()/stream_with_tools().

        Note: asyncio.CancelledError is a BaseException, not caught by the
        `except Exception` branches in the callers below — a hard
        cancellation mid-call is reported as success (error stays None) since
        nothing in the codebase cancels a task mid-Claude-call today.
        """
        if self._on_api_call is None:
            return
        record = ApiCallRecord(
            source=source,
            caller=caller,
            model=model,
            success=error is None,
            duration_ms=(time.perf_counter() - start) * 1000,
            error=str(error) if error is not None else None,
        )
        try:
            await self._on_api_call(record)
        except Exception:
            logger.exception("on_api_call callback failed")

    @staticmethod
    def _build_client(api_key: str, auth_token: str = "") -> anthropic.AsyncAnthropic:
        """
        Construct the Anthropic client.

        Precedence: an explicit ``ANTHROPIC_API_KEY`` wins; otherwise an explicit
        ``ANTHROPIC_AUTH_TOKEN`` (e.g. the long-lived OAuth token printed by
        `claude setup-token` — note this is a Bearer token, not an API key, so it
        must go through ``auth_token=``, not ``api_key=``); otherwise the client is
        built with no explicit credential, letting the SDK resolve a Claude
        subscription / OAuth login or an on-disk profile itself.
        """
        try:
            if api_key:
                return anthropic.AsyncAnthropic(api_key=api_key)
            if auth_token:
                return anthropic.AsyncAnthropic(auth_token=auth_token)
            return anthropic.AsyncAnthropic()
        except anthropic.AnthropicError as exc:
            raise RuntimeError(_NO_CREDENTIALS_HELP) from exc

    async def send(
        self,
        user_message: str,
        conversation_history: Optional[list[dict]] = None,
    ) -> ClaudeResponse:
        """
        Send a message to Claude and return a structured response.
        Detects if Claude is asking a question (needs clarification).
        """
        messages = conversation_history or self._conversation_history
        messages = list(messages) + [{"role": "user", "content": user_message}]

        full_response = ""
        kwargs: dict[str, Any] = {
            "model": self._cfg.sdk.model,
            "max_tokens": self._cfg.sdk.max_tokens,
            "system": SYSTEM_PROMPT,
            "messages": messages,
        }
        if self._cfg.sdk.temperature is not None:
            kwargs["temperature"] = self._cfg.sdk.temperature

        start = time.perf_counter()
        error: Optional[BaseException] = None
        try:
            async with self._client.messages.stream(**kwargs) as stream:
                async for text_chunk in stream.text_stream:
                    full_response += text_chunk
        except anthropic.AuthenticationError as exc:
            error = exc
            raise RuntimeError(_NO_CREDENTIALS_HELP) from exc
        except TypeError as exc:
            # The SDK raises a bare TypeError (not AuthenticationError) when it
            # can't resolve any credential at all — this happens while building
            # request headers, before any network call.
            if "Could not resolve authentication method" in str(exc):
                error = exc
                raise RuntimeError(_NO_CREDENTIALS_HELP) from exc
            error = exc
            raise
        except Exception as exc:
            error = exc
            raise
        finally:
            await self._report_api_call("send", kwargs["model"], start, error)

        # Detect if response ends with a question
        needs_clarification = is_question(full_response)
        question = full_response if needs_clarification else None

        # Update internal history
        self._conversation_history = messages + [
            {"role": "assistant", "content": full_response}
        ]

        return ClaudeResponse(
            text=full_response,
            needs_clarification=needs_clarification,
            clarification_question=question,
        )

    async def stream_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        tool_choice: Optional[dict[str, Any]] = None,
        system: str = AGENT_SYSTEM_PROMPT,
        caller: str = "",
    ) -> AssistantTurn:
        """
        One turn of the agentic tool-use loop: send `messages` (+ `tools`) to
        Claude via the SDK's native tool-use and return the response as a
        structured AssistantTurn.

        This method does NOT loop itself and does NOT execute any tool —
        AgentLoop drives the loop, dispatching each tool_use through per-tool
        risk classification and approval (SecurityPolicy.classify_tool_call /
        require_tool_approval) before ever calling the tool's execute(), then
        calling this method again with the tool_result appended. The SDK has
        no way to pause mid-turn for a human approval, so the loop must live
        outside it.

        `tool_choice` forces a specific tool call (e.g. the Planner forcing
        its single `emit_plan` tool) — omitted by default, which leaves the
        SDK's own default (the model chooses freely whether/which tool to
        call). `system` defaults to the agent execution prompt but can be
        overridden (e.g. the Planner's own system prompt). `caller` (e.g.
        "planner"/"agent_loop") is forwarded to the on_api_call hook so an
        external log can tell a planning call apart from an AgentLoop
        iteration — both otherwise look identical (same method, same model).
        """
        kwargs: dict[str, Any] = {
            "model": self._cfg.sdk.model,
            "max_tokens": self._cfg.sdk.max_tokens,
            "system": system,
            "messages": messages,
            "tools": tools,
        }
        if self._cfg.sdk.temperature is not None:
            kwargs["temperature"] = self._cfg.sdk.temperature
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice

        start = time.perf_counter()
        error: Optional[BaseException] = None
        try:
            async with self._client.messages.stream(**kwargs) as stream:
                message = await stream.get_final_message()
        except anthropic.AuthenticationError as exc:
            error = exc
            raise RuntimeError(_NO_CREDENTIALS_HELP) from exc
        except TypeError as exc:
            if "Could not resolve authentication method" in str(exc):
                error = exc
                raise RuntimeError(_NO_CREDENTIALS_HELP) from exc
            error = exc
            raise
        except Exception as exc:
            error = exc
            raise
        finally:
            await self._report_api_call(
                "stream_with_tools", kwargs["model"], start, error, caller=caller
            )

        text_parts: list[str] = []
        tool_uses: list[ToolUseRequest] = []
        content_blocks: list[dict[str, Any]] = []

        for block in message.content:
            if block.type == "text":
                text_parts.append(block.text)
                content_blocks.append({"type": "text", "text": block.text})
            elif block.type == "tool_use":
                tool_uses.append(ToolUseRequest(id=block.id, name=block.name, input=block.input))
                content_blocks.append(
                    {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
                )
            # Other block types (e.g. thinking) are neither narration nor a
            # tool call the loop can act on; they're intentionally dropped
            # rather than echoed back as unrecognized content.

        return AssistantTurn(
            text="".join(text_parts),
            tool_uses=tool_uses,
            stop_reason=message.stop_reason,
            content_blocks=content_blocks,
        )

    @staticmethod
    def build_tool_result_message(results: list[dict[str, Any]]) -> dict[str, Any]:
        """
        Build the {"role": "user", "content": [tool_result, ...]} message the
        Anthropic API expects immediately after an assistant turn containing
        tool_use blocks.

        Each item in `results`: {"tool_use_id": str, "content": str,
        "is_error": bool (optional, default False)}.
        """
        content: list[dict[str, Any]] = []
        for r in results:
            block: dict[str, Any] = {
                "type": "tool_result",
                "tool_use_id": r["tool_use_id"],
                "content": r["content"],
            }
            if r.get("is_error"):
                block["is_error"] = True
            content.append(block)
        return {"role": "user", "content": content}

    async def send_to_claude_code(
        self,
        prompt: str,
        workspace_path: str,
        timeout: Optional[int] = None,
    ) -> dict:
        """
        Execute a task via Claude Code CLI with --output-format json.
        Used for actual file/git operations — NOT for reasoning.
        """
        timeout = timeout or self._cfg.cli.timeout_seconds
        cmd = [
            self._cfg.cli.command,
            "--output-format", "json",
            "--print",
            prompt,
        ]
        logger.info("Invoking Claude Code CLI: %s", " ".join(cmd[:3]))

        # If an API key or auth token is configured, hand it to the CLI subprocess
        # (which only inherits the process environment). With neither set, the CLI
        # uses its own subscription / OAuth login instead.
        env = None
        if self._api_key:
            env = {**os.environ, "ANTHROPIC_API_KEY": self._api_key}
        elif self._auth_token:
            env = {**os.environ, "ANTHROPIC_AUTH_TOKEN": self._auth_token}

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                cwd=workspace_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            stdout, stderr = await asyncio.wait_for(
                proc.communicate(), timeout=float(timeout)
            )

            if proc.returncode != 0:
                return {
                    "success": False,
                    "error": stderr.decode().strip(),
                    "output": stdout.decode().strip(),
                }

            raw_output = stdout.decode().strip()
            try:
                return json.loads(raw_output)
            except json.JSONDecodeError:
                # CLI output is plain text — wrap it
                return {"success": True, "output": raw_output}

        except asyncio.TimeoutError:
            return {"success": False, "error": f"Claude Code CLI timed out after {timeout}s"}
        except FileNotFoundError:
            return {
                "success": False,
                "error": (
                    "Claude Code CLI not found. "
                    "Install it with: npm install -g @anthropic-ai/claude-code"
                ),
            }

    def reset_history(self) -> None:
        self._conversation_history.clear()
