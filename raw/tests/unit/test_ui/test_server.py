"""
Unit tests — UIServer (backfilling a pre-existing coverage gap + Agentic Core
integration: fixing event-bus field-name mismatches against AgentLoop's real
payloads, subscribing to the plan lifecycle events the live UI panel needs,
and making the WebSocket two-way for typed commands + approval clicks).

Event-bus handler tests exercise the REAL registered closures (via a live
EventBus, publish, then inspect what UIServer._broadcast was called with) —
not reimplementations of the dispatch logic.
"""
from __future__ import annotations

import json

import pytest
from aiohttp.test_utils import TestClient, TestServer

from raw.audit.audit_logger import AuditLogger, AuditResult
from raw.core.lifecycle.event_bus import Event, EventBus, EventType
from raw.ui.server import UIServer


@pytest.fixture
async def bus():
    b = EventBus()
    await b.start()
    yield b
    await b.stop()


@pytest.fixture
def ui(bus) -> UIServer:
    return UIServer(bus)


@pytest.fixture
def broadcasts(ui) -> list[dict]:
    """Capture every _broadcast(...) call without needing a real WS client
    (which _broadcast otherwise no-ops for)."""
    captured: list[dict] = []

    async def spy(data):
        captured.append(data)

    ui._broadcast = spy
    return captured


class TestExistingEventForwarding:
    async def test_state_change_broadcasts_new_state(self, bus, broadcasts):
        await bus.publish(
            Event(type=EventType.STATE_CHANGED, payload={"from": "IDLE", "to": "LISTENING"})
        )
        await bus.stop()
        assert broadcasts == [{"type": "state_change", "state": "LISTENING"}]

    async def test_tts_speak_broadcasts_assistant_message(self, bus, broadcasts):
        await bus.publish(Event(type=EventType.TTS_SPEAK_REQUEST, payload={"text": "hi there"}))
        await bus.stop()
        assert broadcasts == [{"type": "message", "role": "assistant", "text": "hi there"}]

    async def test_transcription_broadcasts_transcript(self, bus, broadcasts):
        await bus.publish(
            Event(
                type=EventType.TRANSCRIPTION_COMPLETE,
                payload={"text": "search for cats", "confidence": 0.87},
            )
        )
        await bus.stop()
        assert broadcasts == [
            {"type": "transcript", "text": "search for cats", "confidence": 0.87}
        ]


class TestApprovalNeededFieldNames:
    """Regression: AgentLoop publishes APPROVAL_NEEDED with keys
    approval_id/prompt/risk/description — the UI handler previously read
    action/risk_level (keys nothing ever actually published), silently
    dropping the action description and risk level from the browser UI."""

    async def test_forwards_description_and_risk_from_agent_loop_shaped_payload(
        self, bus, broadcasts
    ):
        await bus.publish(
            Event(
                type=EventType.APPROVAL_NEEDED,
                payload={
                    "approval_id": "aid-1",
                    "prompt": "This action will browser.click(...). Do you approve?",
                    "risk": "SENSITIVE",
                    "description": "browser.click(selector='#submit')",
                },
            )
        )
        await bus.stop()
        assert broadcasts == [
            {
                "type": "approval_needed",
                "action": "browser.click(selector='#submit')",
                "risk": "SENSITIVE",
                "approval_id": "aid-1",
                "prompt": "This action will browser.click(...). Do you approve?",
            }
        ]


class TestExecutionProgressFieldNames:
    """Regression: AgentLoop publishes EXECUTION_PROGRESS with keys
    tool/result — the UI handler previously read "text" (a key nothing ever
    published), so every progress update reached the browser as an empty
    string."""

    async def test_forwards_tool_and_result_from_agent_loop_shaped_payload(self, bus, broadcasts):
        await bus.publish(
            Event(
                type=EventType.EXECUTION_PROGRESS,
                payload={"tool": "browser", "result": "Navigated to https://example.com"},
            )
        )
        await bus.stop()
        assert broadcasts == [
            {
                "type": "execution_progress",
                "tool": "browser",
                "result": "Navigated to https://example.com",
            }
        ]


class TestPlanLifecycleEvents:
    """New: the live plan/steps panel needs EXECUTION_STARTED/COMPLETE/FAILED,
    which AgentLoop already publishes but nothing subscribed to before."""

    async def test_execution_started_broadcasts_plan_started(self, bus, broadcasts):
        await bus.publish(
            Event(
                type=EventType.EXECUTION_STARTED,
                payload={"intent": "Research Japan travel", "step_count": 3},
            )
        )
        await bus.stop()
        assert broadcasts == [
            {"type": "plan_started", "intent": "Research Japan travel", "step_count": 3}
        ]

    async def test_execution_complete_broadcasts_plan_complete(self, bus, broadcasts):
        await bus.publish(
            Event(
                type=EventType.EXECUTION_COMPLETE,
                payload={"text": "Here are the top destinations.", "iterations": 4},
            )
        )
        await bus.stop()
        assert broadcasts == [
            {"type": "plan_complete", "text": "Here are the top destinations.", "iterations": 4}
        ]

    async def test_execution_failed_broadcasts_plan_failed(self, bus, broadcasts):
        await bus.publish(
            Event(
                type=EventType.EXECUTION_FAILED,
                payload={"reason": "max_iterations_exceeded"},
            )
        )
        await bus.stop()
        assert broadcasts == [{"type": "plan_failed", "reason": "max_iterations_exceeded"}]


class TestInboundMessageHandling:
    """The WebSocket is now two-way: typed commands and approval clicks route
    through registered handlers rather than main.py polling anything."""

    async def test_command_message_invokes_command_handler(self, ui):
        received = []

        async def on_command(text: str) -> None:
            received.append(text)

        ui.set_command_handler(on_command)
        await ui._handle_inbound_message(json.dumps({"type": "command", "text": "search for cats"}))

        assert received == ["search for cats"]

    async def test_approval_message_invokes_approval_handler(self, ui):
        received = []

        async def on_approval(approval_id: str, granted: bool) -> None:
            received.append((approval_id, granted))

        ui.set_approval_handler(on_approval)
        await ui._handle_inbound_message(
            json.dumps({"type": "approval", "approval_id": "aid-1", "granted": True})
        )

        assert received == [("aid-1", True)]

    async def test_denied_approval_passes_false(self, ui):
        received = []

        async def on_approval(approval_id: str, granted: bool) -> None:
            received.append((approval_id, granted))

        ui.set_approval_handler(on_approval)
        await ui._handle_inbound_message(
            json.dumps({"type": "approval", "approval_id": "aid-1", "granted": False})
        )

        assert received == [("aid-1", False)]

    async def test_command_with_empty_text_is_ignored(self, ui):
        received = []

        async def on_command(text: str) -> None:
            received.append(text)

        ui.set_command_handler(on_command)
        await ui._handle_inbound_message(json.dumps({"type": "command", "text": "   "}))

        assert received == []

    async def test_malformed_json_does_not_raise(self, ui):
        await ui._handle_inbound_message("{not valid json")  # must not raise

    async def test_unknown_message_type_does_not_raise(self, ui):
        await ui._handle_inbound_message(json.dumps({"type": "something_else"}))  # must not raise

    async def test_command_message_without_handler_registered_does_not_raise(self, ui):
        # No set_command_handler() call at all — must not raise (main.py may
        # not have wired one up yet, or ever, in a read-only setup).
        await ui._handle_inbound_message(json.dumps({"type": "command", "text": "hello"}))

    async def test_stop_message_invokes_stop_handler(self, ui):
        received = []

        async def on_stop() -> None:
            received.append(True)

        ui.set_stop_handler(on_stop)
        await ui._handle_inbound_message(json.dumps({"type": "stop"}))

        assert received == [True]

    async def test_stop_message_without_handler_registered_does_not_raise(self, ui):
        await ui._handle_inbound_message(json.dumps({"type": "stop"}))

    async def test_tts_enabled_defaults_on(self, ui):
        assert ui.tts_enabled is True

    async def test_tts_enabled_message_toggles_flag(self, ui):
        await ui._handle_inbound_message(json.dumps({"type": "tts_enabled", "enabled": False}))
        assert ui.tts_enabled is False

        await ui._handle_inbound_message(json.dumps({"type": "tts_enabled", "enabled": True}))
        assert ui.tts_enabled is True

    async def test_muting_tts_still_broadcasts_assistant_message(self, bus, ui, broadcasts):
        # The whole point of the toggle: text still reaches the window, only
        # audio playback (main.py's on_tts_request) is skipped.
        await ui._handle_inbound_message(json.dumps({"type": "tts_enabled", "enabled": False}))
        await bus.publish(Event(type=EventType.TTS_SPEAK_REQUEST, payload={"text": "hi there"}))
        await bus.stop()
        assert broadcasts == [{"type": "message", "role": "assistant", "text": "hi there"}]


@pytest.fixture
async def audit(tmp_path) -> AuditLogger:
    logger = AuditLogger(tmp_path / "audit.jsonl")
    await logger.initialize()
    return logger


class TestActivityPage:
    async def test_serves_html(self, bus):
        ui = UIServer(bus)
        resp = await ui._handle_activity(None)
        assert resp.content_type == "text/html"
        assert "Activity Log" in resp.text

    async def test_reachable_over_real_http(self, bus):
        # A direct handler call (above) verifies content but not that the
        # route is actually registered on the right path/method — this hits
        # the real aiohttp router.
        ui = UIServer(bus)
        async with TestClient(TestServer(ui._app)) as client:
            resp = await client.get("/activity")
            assert resp.status == 200
            assert "text/html" in resp.headers["Content-Type"]


class TestAuditLogApi:
    async def test_returns_empty_list_when_no_audit_configured(self, bus):
        ui = UIServer(bus)  # no audit= passed — matches the ~20 other tests in this file
        resp = await ui._handle_audit_log_api(None)
        assert resp.status == 200
        assert json.loads(resp.text) == []

    async def test_returns_recent_entries_from_the_audit_log(self, bus, audit):
        await audit.log(user_command="first", result=AuditResult.SUCCESS)
        await audit.log(user_command="second", result=AuditResult.SUCCESS)
        ui = UIServer(bus, audit=audit)

        resp = await ui._handle_audit_log_api(None)

        entries = json.loads(resp.text)
        assert [e["user_command"] for e in entries] == ["first", "second"]

    async def test_reachable_over_real_http(self, bus, audit):
        await audit.log(user_command="via http", result=AuditResult.SUCCESS)
        ui = UIServer(bus, audit=audit)
        async with TestClient(TestServer(ui._app)) as client:
            resp = await client.get("/api/audit-log")
            assert resp.status == 200
            entries = await resp.json()
            assert entries[0]["user_command"] == "via http"
