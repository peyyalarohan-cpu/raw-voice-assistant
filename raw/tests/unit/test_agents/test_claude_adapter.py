"""
Unit tests — ClaudeAdapter.stream_with_tools() (Agentic Core tool-use primitive).

These tests never touch the network: `messages.stream()` is monkeypatched on
the adapter's already-constructed SDK client with a fake async context
manager, built from the REAL `anthropic.types` response objects so the
fakes match the SDK's actual shape rather than an invented one.
"""
from __future__ import annotations

import anthropic
import httpx
import pytest
from anthropic.types import TextBlock, ToolUseBlock

from raw.agents.claude_adapter.claude_adapter import (
    AGENT_SYSTEM_PROMPT,
    ApiCallRecord,
    ToolUseRequest,
    is_question,
)
from raw.tests.unit.test_agents.fakes import (
    RaisingFakeStreamFactory,
    RecordingFakeStreamFactory,
    make_message,
    make_wired_adapter,
)


@pytest.fixture
def wired_adapter():
    return make_wired_adapter()


class TestStreamWithToolsTextOnly:
    async def test_returns_text_when_no_tool_use(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="Hello there")], "end_turn")
        wired_adapter._client.messages.stream = RecordingFakeStreamFactory(message)

        turn = await wired_adapter.stream_with_tools(
            messages=[{"role": "user", "content": "hi"}], tools=[]
        )

        assert turn.text == "Hello there"
        assert turn.tool_uses == []
        assert turn.stop_reason == "end_turn"


class TestStreamWithToolsToolUse:
    async def test_extracts_tool_use_blocks(self, wired_adapter):
        message = make_message(
            [ToolUseBlock(type="tool_use", id="toolu_1", name="browser", input={"url": "x"})],
            "tool_use",
        )
        wired_adapter._client.messages.stream = RecordingFakeStreamFactory(message)

        turn = await wired_adapter.stream_with_tools(messages=[], tools=[])

        assert turn.tool_uses == [ToolUseRequest(id="toolu_1", name="browser", input={"url": "x"})]
        assert turn.stop_reason == "tool_use"
        assert turn.text == ""

    async def test_mixed_text_and_tool_use_preserves_both(self, wired_adapter):
        tool_use_input = {"action": "read"}
        message = make_message(
            [
                TextBlock(type="text", text="Let me check that for you."),
                ToolUseBlock(
                    type="tool_use", id="toolu_2", name="filesystem", input=tool_use_input
                ),
            ],
            "tool_use",
        )
        wired_adapter._client.messages.stream = RecordingFakeStreamFactory(message)

        turn = await wired_adapter.stream_with_tools(messages=[], tools=[])

        assert turn.text == "Let me check that for you."
        assert len(turn.tool_uses) == 1
        assert turn.tool_uses[0].name == "filesystem"
        # content_blocks must be re-sendable as the next turn's assistant message
        assert turn.content_blocks == [
            {"type": "text", "text": "Let me check that for you."},
            {"type": "tool_use", "id": "toolu_2", "name": "filesystem", "input": tool_use_input},
        ]


class TestSendHonorsConfiguredTemperature:
    """send() declares ClaudeSDKConfig.temperature but silently ignored it —
    a config value that has no effect is a latent bug in the exact request
    this method builds."""

    async def test_send_passes_configured_temperature_to_sdk(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="Hi.")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory
        wired_adapter._cfg.sdk.temperature = 0.7

        await wired_adapter.send("hello")

        assert factory.calls[0]["temperature"] == 0.7

    async def test_send_omits_temperature_when_not_configured(self, wired_adapter):
        """Newer models (e.g. claude-sonnet-5) reject an explicit temperature
        with a 400 invalid_request_error ("temperature is deprecated for this
        model") — so when unset, the field must not be sent at all rather than
        defaulting to some numeric value."""
        message = make_message([TextBlock(type="text", text="Hi.")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory
        wired_adapter._cfg.sdk.temperature = None

        await wired_adapter.send("hello")

        assert "temperature" not in factory.calls[0]


class TestStreamWithToolsRequestShape:
    async def test_passes_model_tools_messages_and_temperature(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory
        wired_adapter._cfg.sdk.temperature = 0.3
        tool_schemas = [{"name": "browser", "description": "d", "input_schema": {}}]
        convo = [{"role": "user", "content": "search for cats"}]

        await wired_adapter.stream_with_tools(messages=convo, tools=tool_schemas)

        assert len(factory.calls) == 1
        call = factory.calls[0]
        assert call["model"] == wired_adapter._cfg.sdk.model
        assert call["max_tokens"] == wired_adapter._cfg.sdk.max_tokens
        assert call["temperature"] == 0.3
        assert call["tools"] == tool_schemas
        assert call["messages"] == convo

    async def test_omits_temperature_when_not_configured(self, wired_adapter):
        """Mirrors send()'s omission: some models 400 on an explicit
        temperature at all, so None must mean "don't send the field"."""
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory
        wired_adapter._cfg.sdk.temperature = None

        await wired_adapter.stream_with_tools(messages=[], tools=[])

        assert "temperature" not in factory.calls[0]

    async def test_omits_tool_choice_when_not_given(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory

        await wired_adapter.stream_with_tools(messages=[], tools=[])

        assert "tool_choice" not in factory.calls[0]

    async def test_passes_tool_choice_when_given(self, wired_adapter):
        message = make_message(
            [ToolUseBlock(type="tool_use", id="toolu_1", name="emit_plan", input={})], "tool_use"
        )
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory
        forced = {"type": "tool", "name": "emit_plan"}

        await wired_adapter.stream_with_tools(messages=[], tools=[], tool_choice=forced)

        assert factory.calls[0]["tool_choice"] == forced

    async def test_default_system_prompt_is_agent_prompt(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory

        await wired_adapter.stream_with_tools(messages=[], tools=[])

        assert factory.calls[0]["system"] == AGENT_SYSTEM_PROMPT

    async def test_custom_system_prompt_overrides_default(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        factory = RecordingFakeStreamFactory(message)
        wired_adapter._client.messages.stream = factory

        await wired_adapter.stream_with_tools(
            messages=[], tools=[], system="You are RAW's task planner."
        )

        assert factory.calls[0]["system"] == "You are RAW's task planner."


class TestStreamWithToolsAuthErrors:
    async def test_wraps_authentication_error(self, wired_adapter):
        req = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
        resp = httpx.Response(status_code=401, request=req)
        auth_err = anthropic.AuthenticationError("bad key", response=resp, body=None)
        wired_adapter._client.messages.stream = RaisingFakeStreamFactory(auth_err)

        with pytest.raises(RuntimeError, match="No Claude credentials found"):
            await wired_adapter.stream_with_tools(messages=[], tools=[])

    async def test_wraps_bare_typeerror_credential_message(self, wired_adapter):
        wired_adapter._client.messages.stream = RaisingFakeStreamFactory(
            TypeError("Could not resolve authentication method")
        )

        with pytest.raises(RuntimeError, match="No Claude credentials found"):
            await wired_adapter.stream_with_tools(messages=[], tools=[])

    async def test_reraises_unrelated_typeerror(self, wired_adapter):
        wired_adapter._client.messages.stream = RaisingFakeStreamFactory(
            TypeError("some other unrelated bug")
        )

        with pytest.raises(TypeError, match="some other unrelated bug"):
            await wired_adapter.stream_with_tools(messages=[], tools=[])


class TestApiCallObservability:
    """on_api_call is a purely observational hook for external logging (e.g.
    the audit-log-backed activity page) — it must fire with accurate fields
    on both success and failure, and must NEVER change what exception (if
    any) the caller of send()/stream_with_tools() actually sees."""

    async def test_send_success_reports_a_success_record(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="Hi.")], "end_turn")
        wired_adapter._client.messages.stream = RecordingFakeStreamFactory(message)
        records: list[ApiCallRecord] = []

        async def collect(record: ApiCallRecord) -> None:
            records.append(record)

        wired_adapter._on_api_call = collect

        await wired_adapter.send("hello")

        assert len(records) == 1
        assert records[0].source == "send"
        assert records[0].success is True
        assert records[0].error is None
        assert records[0].model == wired_adapter._cfg.sdk.model
        assert records[0].duration_ms >= 0

    async def test_send_failure_reports_failure_record_and_still_raises(self, wired_adapter):
        # RuntimeError is exactly the class of error that used to propagate
        # uncaught (e.g. a real RateLimitError) — the wrapping must not change
        # that, only observe it.
        wired_adapter._client.messages.stream = RaisingFakeStreamFactory(RuntimeError("boom"))
        records: list[ApiCallRecord] = []

        async def collect(record: ApiCallRecord) -> None:
            records.append(record)

        wired_adapter._on_api_call = collect

        with pytest.raises(RuntimeError, match="boom"):
            await wired_adapter.send("hello")

        assert len(records) == 1
        assert records[0].success is False
        assert records[0].error is not None
        assert "boom" in records[0].error

    async def test_raising_callback_does_not_mask_the_real_exception(self, wired_adapter):
        """The critical fix: a broken logging callback must never replace the
        real exception the caller was already going to see."""
        wired_adapter._client.messages.stream = RaisingFakeStreamFactory(
            RuntimeError("original failure")
        )

        async def bad_callback(record: ApiCallRecord) -> None:
            raise ValueError("logging callback exploded")

        wired_adapter._on_api_call = bad_callback

        with pytest.raises(RuntimeError, match="original failure"):
            await wired_adapter.send("hello")

    async def test_stream_with_tools_reports_caller(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        wired_adapter._client.messages.stream = RecordingFakeStreamFactory(message)
        records: list[ApiCallRecord] = []

        async def collect(record: ApiCallRecord) -> None:
            records.append(record)

        wired_adapter._on_api_call = collect

        await wired_adapter.stream_with_tools(messages=[], tools=[], caller="planner")

        assert len(records) == 1
        assert records[0].source == "stream_with_tools"
        assert records[0].caller == "planner"
        assert records[0].success is True

    async def test_on_api_call_none_is_a_safe_default(self, wired_adapter):
        message = make_message([TextBlock(type="text", text="ok")], "end_turn")
        wired_adapter._client.messages.stream = RecordingFakeStreamFactory(message)
        wired_adapter._on_api_call = None

        turn = await wired_adapter.stream_with_tools(messages=[], tools=[])

        assert turn.text == "ok"


class TestIsQuestion:
    """Backfilling coverage for the pre-existing question-detection heuristic
    (now a reusable module function — AgentLoop needs it too, to notice when
    Claude's final turn is actually a clarifying question to the user)."""

    def test_detects_trailing_question_mark(self) -> None:
        assert is_question("Should I proceed with deleting the file?") is True

    def test_plain_statement_is_not_a_question(self) -> None:
        assert is_question("I found 10 destinations and summarized them below.") is False

    def test_detects_would_you_like_phrasing_without_question_mark(self) -> None:
        assert is_question("Would you like me to continue") is True

    def test_only_the_last_sentence_is_checked(self) -> None:
        # A question mark earlier in the text shouldn't matter if the final
        # sentence is a plain statement.
        text = "Did you mean Chrome? Never mind, I'll just use the default browser."
        assert is_question(text) is False

    def test_wh_question_at_end_is_detected(self) -> None:
        assert is_question("I've read the page. Which section should I summarize?") is True

    def test_empty_string_is_not_a_question(self) -> None:
        assert is_question("") is False


class TestBuildToolResultMessage:
    def test_shape_for_successful_result(self, wired_adapter):
        msg = wired_adapter.build_tool_result_message(
            [{"tool_use_id": "toolu_1", "content": "file contents here"}]
        )
        assert msg == {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "toolu_1", "content": "file contents here"}
            ],
        }

    def test_includes_is_error_flag_when_set(self, wired_adapter):
        msg = wired_adapter.build_tool_result_message(
            [{"tool_use_id": "toolu_1", "content": "boom", "is_error": True}]
        )
        assert msg["content"][0]["is_error"] is True

    def test_omits_is_error_when_false(self, wired_adapter):
        msg = wired_adapter.build_tool_result_message(
            [{"tool_use_id": "toolu_1", "content": "ok", "is_error": False}]
        )
        assert "is_error" not in msg["content"][0]

    def test_multiple_results_in_one_message(self, wired_adapter):
        msg = wired_adapter.build_tool_result_message(
            [
                {"tool_use_id": "toolu_1", "content": "a"},
                {"tool_use_id": "toolu_2", "content": "b"},
            ]
        )
        assert len(msg["content"]) == 2
