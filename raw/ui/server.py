"""
RAW UI Server — aiohttp HTTP + WebSocket server.

Serves the HTML frontend on http://localhost:7333
Pushes real-time events from the event bus to all connected browsers via WebSocket.

WebSocket message format (server → client):
  {"type": "state_change",      "state": "LISTENING"}
  {"type": "wake_score",        "score": 0.45}
  {"type": "vad_level",         "level": 0.8}
  {"type": "transcript",        "text": "...", "confidence": 0.92}
  {"type": "message",           "role": "user"|"assistant", "text": "..."}
  {"type": "approval_needed",   "action": "...", "risk": "SENSITIVE"|"CRITICAL",
                                 "approval_id": "...", "prompt": "..."}
  {"type": "plan_started",      "intent": "...", "step_count": 3}
  {"type": "execution_progress","tool": "browser", "result": "..."}
  {"type": "plan_complete",     "text": "...", "iterations": 4}
  {"type": "plan_failed",       "reason": "..."}
  {"type": "error",             "text": "..."}

WebSocket message format (client → server) — the chat box, approve/deny
buttons, and the Stop button; see set_command_handler / set_approval_handler /
set_stop_handler:
  {"type": "command",     "text": "search for cats"}
  {"type": "approval",    "approval_id": "...", "granted": true}
  {"type": "stop"}
  {"type": "tts_enabled", "enabled": false}
"""
from __future__ import annotations

import asyncio
import json
import logging
import webbrowser
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from aiohttp import web

from raw.audit.audit_logger import AuditLogger
from raw.core.lifecycle.event_bus import Event, EventBus, EventType

logger = logging.getLogger(__name__)

PORT = 7333
STATIC_DIR = Path(__file__).parent / "static"

CommandHandler = Callable[[str], Awaitable[None]]
ApprovalHandler = Callable[[str, bool], Awaitable[None]]
StopHandler = Callable[[], Awaitable[None]]


class UIServer:
    """
    Bridges the RAW event bus to the browser UI via WebSocket (two-way: state
    flows out, typed commands and approval clicks flow in).
    Also serves the static HTML frontend.
    """

    def __init__(self, event_bus: EventBus, audit: AuditLogger | None = None) -> None:
        self._bus = event_bus
        self._audit = audit
        # "Read response" toggle in the UI header. When False, TTS_SPEAK_REQUEST
        # events still render as assistant bubbles (on_tts_speak below) but
        # main.py skips actual audio playback.
        self.tts_enabled = True
        self._clients: set[web.WebSocketResponse] = set()
        self._app = web.Application()
        self._runner: web.AppRunner | None = None
        self._on_command: CommandHandler | None = None
        self._on_approval: ApprovalHandler | None = None
        self._on_stop: StopHandler | None = None
        self._setup_routes()
        self._subscribe_to_events()

    def set_command_handler(self, handler: CommandHandler) -> None:
        """Called with the typed text whenever the UI chat box submits a command."""
        self._on_command = handler

    def set_approval_handler(self, handler: ApprovalHandler) -> None:
        """Called with (approval_id, granted) whenever the UI's approve/deny button is clicked."""
        self._on_approval = handler

    def set_stop_handler(self, handler: StopHandler) -> None:
        """Called whenever the UI's Stop button is clicked."""
        self._on_stop = handler

    def _setup_routes(self) -> None:
        self._app.router.add_get("/", self._handle_index)
        self._app.router.add_get("/ws", self._handle_websocket)
        self._app.router.add_get("/activity", self._handle_activity)
        self._app.router.add_get("/api/audit-log", self._handle_audit_log_api)

    def _subscribe_to_events(self) -> None:
        """Forward relevant event bus events to all WS clients."""

        async def on_state_change(event: Event) -> None:
            await self._broadcast({"type": "state_change", "state": event.payload.get("to", "")})

        async def on_tts_speak(event: Event) -> None:
            text = event.payload.get("text", "")
            await self._broadcast({"type": "message", "role": "assistant", "text": text})

        async def on_transcription(event: Event) -> None:
            await self._broadcast({
                "type": "transcript",
                "text": event.payload.get("text", ""),
                "confidence": event.payload.get("confidence", 1.0),
            })

        async def on_approval_needed(event: Event) -> None:
            # Field names match what SecurityPolicy/AgentLoop actually publish
            # (description/risk) — NOT action/risk_level, which nothing ever did.
            await self._broadcast({
                "type": "approval_needed",
                "action": event.payload.get("description", ""),
                "risk": event.payload.get("risk", "SENSITIVE"),
                "approval_id": event.payload.get("approval_id", ""),
                "prompt": event.payload.get("prompt", ""),
            })

        async def on_plan_started(event: Event) -> None:
            await self._broadcast({
                "type": "plan_started",
                "intent": event.payload.get("intent", ""),
                "step_count": event.payload.get("step_count", 0),
            })

        async def on_progress(event: Event) -> None:
            # Field names match what AgentLoop actually publishes (tool/result)
            # — NOT "text", which nothing ever did.
            await self._broadcast({
                "type": "execution_progress",
                "tool": event.payload.get("tool", ""),
                "result": event.payload.get("result", ""),
            })

        async def on_plan_complete(event: Event) -> None:
            await self._broadcast({
                "type": "plan_complete",
                "text": event.payload.get("text", ""),
                "iterations": event.payload.get("iterations", 0),
            })

        async def on_plan_failed(event: Event) -> None:
            await self._broadcast({
                "type": "plan_failed",
                "reason": event.payload.get("reason", ""),
            })

        async def on_error(event: Event) -> None:
            await self._broadcast({
                "type": "error",
                "text": event.payload.get("message", "An error occurred"),
            })

        async def on_wake(event: Event) -> None:
            await self._broadcast({"type": "wake_detected"})

        async def on_vad_speech_start(event: Event) -> None:
            await self._broadcast({"type": "vad_level", "level": 1.0})

        async def on_vad_speech_end(event: Event) -> None:
            await self._broadcast({"type": "vad_level", "level": 0.0})

        self._bus.subscribe(EventType.STATE_CHANGED, on_state_change)
        self._bus.subscribe(EventType.TTS_SPEAK_REQUEST, on_tts_speak)
        self._bus.subscribe(EventType.TRANSCRIPTION_COMPLETE, on_transcription)
        self._bus.subscribe(EventType.APPROVAL_NEEDED, on_approval_needed)
        self._bus.subscribe(EventType.EXECUTION_STARTED, on_plan_started)
        self._bus.subscribe(EventType.EXECUTION_PROGRESS, on_progress)
        self._bus.subscribe(EventType.EXECUTION_COMPLETE, on_plan_complete)
        self._bus.subscribe(EventType.EXECUTION_FAILED, on_plan_failed)
        self._bus.subscribe(EventType.ERROR, on_error)
        self._bus.subscribe(EventType.WAKE_WORD_DETECTED, on_wake)
        self._bus.subscribe(EventType.VAD_SPEECH_START, on_vad_speech_start)
        self._bus.subscribe(EventType.VAD_SPEECH_END, on_vad_speech_end)

    async def _handle_index(self, request: web.Request) -> web.Response:
        index_path = STATIC_DIR / "index.html"
        return web.Response(
            text=index_path.read_text(encoding="utf-8"),
            content_type="text/html",
        )

    async def _handle_activity(self, request: web.Request) -> web.Response:
        activity_path = STATIC_DIR / "activity.html"
        return web.Response(
            text=activity_path.read_text(encoding="utf-8"),
            content_type="text/html",
        )

    async def _handle_audit_log_api(self, request: web.Request) -> web.Response:
        entries = await self._audit.recent(200) if self._audit else []
        return web.json_response(entries)

    async def _handle_websocket(self, request: web.Request) -> web.WebSocketResponse:
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        self._clients.add(ws)
        logger.info("UI client connected (%d total)", len(self._clients))

        try:
            async for msg in ws:
                if msg.type == web.WSMsgType.TEXT:
                    await self._handle_inbound_message(msg.data)
                elif msg.type == web.WSMsgType.ERROR:
                    logger.warning("UI WebSocket error: %s", ws.exception())
        finally:
            self._clients.discard(ws)
            logger.info("UI client disconnected (%d total)", len(self._clients))

        return ws

    async def _handle_inbound_message(self, raw: str) -> None:
        """Parse one client->server WS message and dispatch to the
        registered command/approval handler. Never raises — a malformed or
        unrecognized message is logged and dropped, not allowed to kill the
        WebSocket connection."""
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.warning("Ignoring malformed WS message: %r", raw[:200])
            return

        msg_type = data.get("type")
        if msg_type == "command":
            text = str(data.get("text", "")).strip()
            if text and self._on_command:
                await self._on_command(text)
        elif msg_type == "approval":
            approval_id = data.get("approval_id", "")
            if approval_id and self._on_approval:
                await self._on_approval(approval_id, bool(data.get("granted", False)))
        elif msg_type == "stop":
            if self._on_stop:
                await self._on_stop()
        elif msg_type == "tts_enabled":
            self.tts_enabled = bool(data.get("enabled", True))
            logger.info("Spoken responses %s", "on" if self.tts_enabled else "off")
        else:
            logger.warning("Ignoring unknown WS message type: %r", msg_type)

    async def _broadcast(self, data: dict[str, Any]) -> None:
        if not self._clients:
            return
        text = json.dumps(data)
        dead: set[web.WebSocketResponse] = set()
        for ws in self._clients:
            try:
                await ws.send_str(text)
            except Exception:
                dead.add(ws)
        self._clients -= dead

    async def start(self) -> None:
        self._runner = web.AppRunner(self._app)
        await self._runner.setup()
        site = web.TCPSite(self._runner, "localhost", PORT)
        await site.start()
        logger.info("RAW UI available at http://localhost:%d", PORT)
        # Open browser after short delay (let server settle)
        asyncio.create_task(self._open_browser())

    async def stop(self) -> None:
        if self._runner:
            await self._runner.cleanup()

    @staticmethod
    async def _open_browser() -> None:
        await asyncio.sleep(1.0)
        webbrowser.open(f"http://localhost:{PORT}")

    async def broadcast_wake_score(self, score: float) -> None:
        await self._broadcast({"type": "wake_score", "score": round(score, 3)})
