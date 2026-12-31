"""
Shared test fakes for the Anthropic SDK streaming interface.

Not a test module itself (no test_ prefix, so pytest won't collect it) — used
by test_claude_adapter.py, test_planner.py, and test_agent_loop.py so all
three fake the same real `anthropic.types` shapes rather than inventing
divergent ones.
"""
from __future__ import annotations

import anthropic
from anthropic.types import Message, Usage

from raw.agents.claude_adapter.claude_adapter import ClaudeAdapter
from raw.config.settings import ClaudeConfig


def make_message(content: list, stop_reason: str = "end_turn") -> Message:
    return Message(
        id="msg_1",
        content=content,
        model="claude-opus-4-6",
        role="assistant",
        stop_reason=stop_reason,
        type="message",
        usage=Usage(input_tokens=10, output_tokens=5),
    )


class FakeStream:
    """Fake AsyncMessageStream: supports `async with ... as stream`,
    `await stream.get_final_message()` (used by stream_with_tools), and
    `async for chunk in stream.text_stream` (used by the plain send() path),
    mirroring the real SDK's shape."""

    def __init__(self, message: Message) -> None:
        self._message = message

    async def __aenter__(self) -> FakeStream:
        return self

    async def __aexit__(self, *exc_info: object) -> bool:
        return False

    async def get_final_message(self) -> Message:
        return self._message

    @property
    async def text_stream(self):
        for block in self._message.content:
            if block.type == "text":
                yield block.text


class RecordingFakeStreamFactory:
    """Stand-in for `client.messages.stream` that records the kwargs it was
    called with and returns a FakeStream wrapping a fixed final message."""

    def __init__(self, message: Message) -> None:
        self.message = message
        self.calls: list[dict] = []

    def __call__(self, **kwargs: object) -> FakeStream:
        self.calls.append(kwargs)
        return FakeStream(self.message)


class SequencedFakeStreamFactory:
    """Like RecordingFakeStreamFactory, but returns a different message on
    each successive call — for testing multi-turn tool-use loops."""

    def __init__(self, messages: list[Message]) -> None:
        self._messages = list(messages)
        self.calls: list[dict] = []

    def __call__(self, **kwargs: object) -> FakeStream:
        self.calls.append(kwargs)
        index = len(self.calls) - 1
        message = self._messages[min(index, len(self._messages) - 1)]
        return FakeStream(message)


class RaisingFakeStreamFactory:
    """Stand-in for `client.messages.stream` whose __aenter__ raises."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    def __call__(self, **kwargs: object) -> RaisingFakeStreamFactory:
        return self

    async def __aenter__(self) -> None:
        raise self._exc

    async def __aexit__(self, *exc_info: object) -> bool:
        return False


def make_wired_adapter() -> ClaudeAdapter:
    """
    Construct a ClaudeAdapter with just enough state for stream_with_tools /
    send to run, bypassing __init__'s env/config loading so tests never
    depend on a real .env or ANTHROPIC_API_KEY being present on the machine.
    """
    adapter = ClaudeAdapter.__new__(ClaudeAdapter)
    adapter._cfg = ClaudeConfig()
    adapter._client = anthropic.AsyncAnthropic(api_key="sk-ant-fake-for-tests")
    adapter._conversation_history = []
    adapter._api_key = "sk-ant-fake-for-tests"
    adapter._auth_token = ""
    adapter._on_api_call = None
    return adapter
