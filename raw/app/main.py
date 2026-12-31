"""
RAW — Main application entry point.
Wires all engines together, starts the event loop.
"""
from __future__ import annotations

import asyncio
import logging
import uuid
from pathlib import Path

import click

from raw.agents.agent_loop.agent_loop import AgentLoop
from raw.agents.claude_adapter.claude_adapter import ApiCallRecord, ClaudeAdapter
from raw.agents.supervisor.planner import Planner
from raw.audit.audit_logger import AuditLogger, AuditResult
from raw.config.settings import get_config
from raw.conversation.session_manager.session_manager import SessionManager
from raw.conversation.state_machine.states import ConversationState
from raw.core.dependency_injection.container import get_container
from raw.core.lifecycle.event_bus import Event, EventBus, EventType
from raw.core.lifecycle.lifecycle import LifecycleManager
from raw.core.startup.logger import configure_logging
from raw.memory.conversation_history.history_manager import MemoryManager
from raw.memory.persistence.database import Database
from raw.security.policies.security_policy import SecurityPolicy
from raw.security.validation.os_guard import OSGuard
from raw.tools.browser.browser_session import BrowserSession
from raw.tools.browser.browser_tool import BrowserTool
from raw.tools.filesystem.filesystem_tool import FilesystemTool
from raw.tools.git.git_tool import GitTool
from raw.tools.registry.tool_registry import ToolRegistry
from raw.tools.system.system_tool import SystemTool
from raw.tools.workspace.workspace_tool import WorkspaceTool
from raw.ui.server import UIServer
from raw.voice.speech_to_text.stt import FasterWhisperSTT
from raw.voice.text_to_speech.tts import PiperTTS
from raw.voice.voice_activity_detection.vad import SileroVAD
from raw.voice.wake_word.wake_word_detector import WakeWordDetector

logger = logging.getLogger(__name__)


async def run(workspace_path: str | None = None) -> None:
    config = get_config()

    configure_logging(config.raw.log_level, Path(config.raw.log_dir))
    logger.info("RAW starting up")

    lifecycle = LifecycleManager()
    bus = EventBus()

    # ── Database & Memory ──────────────────────────────────────────────────────
    db = Database(config.memory.db_path)
    memory = MemoryManager(db, config.memory.max_conversation_history)

    # ── Audit ──────────────────────────────────────────────────────────────────
    audit = AuditLogger(Path(config.raw.log_dir) / "audit.jsonl")

    # ── Security ───────────────────────────────────────────────────────────────
    security = SecurityPolicy()
    if workspace_path:
        security.add_workspace(workspace_path)

    # ── Tools ──────────────────────────────────────────────────────────────────
    tool_registry = ToolRegistry()
    tool_registry.register(FilesystemTool(security.workspace_guard))
    tool_registry.register(GitTool(security.workspace_guard))
    tool_registry.register(WorkspaceTool(security.workspace_guard))

    browser_session = BrowserSession(
        headless=config.browser.headless,
        nav_timeout_seconds=config.browser.nav_timeout_seconds,
    )
    tool_registry.register(BrowserTool(browser_session))

    os_guard = OSGuard(
        allowed_apps=config.system.allowed_apps,
        allowed_paths=config.system.allowed_paths,
    )
    tool_registry.register(
        SystemTool(
            os_guard,
            media_control_enabled=config.system.media_control_enabled,
            window_control_enabled=config.system.window_control_enabled,
            browser_session=browser_session,
            browser_apps=set(config.system.browser_apps),
        )
    )

    # ── Claude Adapter ─────────────────────────────────────────────────────────
    # Generated here (rather than down by SessionManager, where it used to be)
    # so on_claude_api_call can close over it below and every audit entry —
    # command-level and per-API-call alike — carries the same session id.
    session_id = str(uuid.uuid4())

    async def on_claude_api_call(record: ApiCallRecord) -> None:
        await audit.log(
            user_command="",
            tool=f"claude_api:{record.caller or record.source}",
            result=AuditResult.SUCCESS if record.success else AuditResult.FAILURE,
            tool_args={"model": record.model, "duration_ms": round(record.duration_ms, 1)},
            failure_reason=security.sanitize_for_log(record.error) if record.error else None,
            session_id=session_id,
        )

    claude = ClaudeAdapter(on_api_call=on_claude_api_call)

    # ── Agentic Core (Planner + AgentLoop) ─────────────────────────────────────
    planner = Planner(claude)
    agent_loop = AgentLoop(
        claude_adapter=claude,
        tool_registry=tool_registry,
        security=security,
        audit=audit,
        event_bus=bus,
        max_iterations=config.agent.max_iterations,
    )

    # ── Voice Engine ───────────────────────────────────────────────────────────
    tts = PiperTTS(
        model_name=config.voice.text_to_speech.model,
        sample_rate=config.voice.text_to_speech.sample_rate,
        cache_phrases=config.voice.text_to_speech.cache_common_phrases,
    )
    stt = FasterWhisperSTT(
        model_name=config.voice.speech_to_text.model,
        device=config.voice.speech_to_text.device,
        language=config.voice.speech_to_text.language,
        confidence_threshold=config.voice.speech_to_text.confidence_threshold,
    )
    vad = SileroVAD(
        threshold=config.voice.voice_activity_detection.threshold,
        silence_duration_ms=config.voice.voice_activity_detection.silence_duration_ms,
        min_speech_duration_ms=config.voice.voice_activity_detection.min_speech_duration_ms,
    )
    # Resolve a relative wake-word model path against the repo root so RAW loads
    # the custom model regardless of the current working directory.
    wake_model_path = config.voice.wake_word.model_path
    if wake_model_path is not None and not wake_model_path.is_absolute():
        candidate = Path(__file__).resolve().parents[2] / wake_model_path
        if candidate.exists():
            wake_model_path = candidate
    wake_detector = WakeWordDetector(
        model_path=wake_model_path,
        sensitivity=config.voice.wake_word.sensitivity,
        trigger_frames=config.voice.wake_word.trigger_frames,
        builtin_model=config.voice.wake_word.builtin_model,
    )

    # ── Session Manager ────────────────────────────────────────────────────────
    session = SessionManager(
        session_id=session_id,
        event_bus=bus,
        claude_adapter=claude,
        security=security,
        memory=memory,
        audit=audit,
        planner=planner,
        agent_loop=agent_loop,
        workspace_path=workspace_path,
        timeout_seconds=config.conversation.timeout_seconds,
        long_task_threshold=config.conversation.long_task_threshold_seconds,
        progress_interval=config.conversation.progress_interval_seconds,
        confidence_threshold=config.voice.speech_to_text.confidence_threshold,
        max_retries=config.conversation.max_retries,
        planner_enabled=config.agent.planner_enabled,
    )

    # ── UI Server ──────────────────────────────────────────────────────────────
    ui = UIServer(bus, audit=audit)

    # Forward wake scores from detector to UI. _predict_with_score runs in a
    # thread executor, so capture the running loop here — asyncio.get_event_loop()
    # raises "no current event loop" in a worker thread on Python 3.12+.
    main_loop = asyncio.get_running_loop()
    original_predict = wake_detector._predict_with_score

    def _predict_and_forward(chunk):
        score, prediction = original_predict(chunk)
        if ui._clients:
            main_loop.call_soon_threadsafe(
                lambda s=score: main_loop.create_task(ui.broadcast_wake_score(s))
            )
        return score, prediction

    wake_detector._predict_with_score = _predict_and_forward

    # ── Event wiring ───────────────────────────────────────────────────────────

    async def on_tts_request(event: Event) -> None:
        text = event.payload.get("text", "")
        if not text:
            return
        # "Read response" toggle off: the UI still shows the text (it renders
        # off the same TTS_SPEAK_REQUEST event), we just skip playback. The
        # COMPLETE event must still fire or SessionManager._speak() blocks
        # for its full 30s timeout on every turn.
        if ui.tts_enabled:
            await tts.speak(text, cached=event.payload.get("cached", False))
        await bus.publish(Event(type=EventType.TTS_SPEAK_COMPLETE, source="tts"))

    bus.subscribe(EventType.TTS_SPEAK_REQUEST, on_tts_request)

    async def wait_for_tts_idle(start_timeout: float = 1.5, max_wait: float = 20.0) -> None:
        """Wait until RAW has finished speaking.

        The TTS request is dispatched asynchronously over the event bus, so first
        wait briefly for playback to actually start, then wait for it to finish.
        This keeps RAW from recording its own voice as if it were a command.
        """
        if not ui.tts_enabled:
            return  # nothing will ever play; don't burn start_timeout every turn
        waited = 0.0
        while not tts.is_speaking and waited < start_timeout:
            await asyncio.sleep(0.05)
            waited += 0.05
        waited = 0.0
        while tts.is_speaking and waited < max_wait:
            await asyncio.sleep(0.05)
            waited += 0.05

    async def on_wake() -> None:
        # Only start a turn from a clean IDLE state, and never while RAW is still
        # speaking — otherwise the greeting/response echo re-triggers the wake
        # word and RAW greets in a loop.
        if session.state is not ConversationState.IDLE or tts.is_speaking:
            return
        try:
            await session.handle_wake()  # greet → LISTENING
            # Run the whole conversation turn inside this callback so wake
            # detection stays suspended (the detection loop is blocked awaiting
            # us). This is what makes the mic available for command capture and
            # prevents the self-triggering greet loop.
            while session.state in (
                ConversationState.LISTENING,
                ConversationState.WAITING_FOR_RESPONSE,
            ):
                await wait_for_tts_idle()  # let the greeting / prompt finish first
                text, confidence = await wake_detector.capture_command(vad, stt)
                if not text:
                    await session.cancel_listening()
                    break
                # Surface the user's command in the UI ("You: …"), then act on it.
                await bus.publish(
                    Event(
                        type=EventType.TRANSCRIPTION_COMPLETE,
                        payload={"text": text, "confidence": confidence},
                        source="stt",
                    )
                )
                await session.handle_transcription(text, confidence)
        except Exception:
            logger.exception("Error during voice turn")
            await session.cancel_listening()
        finally:
            # Don't resume wake detection while RAW is still talking.
            await wait_for_tts_idle()

    wake_detector.set_callback(on_wake)

    async def on_ui_command(text: str) -> None:
        # Mirrors the voice path's TRANSCRIPTION_COMPLETE publish so a typed
        # command shows as a "You: ..." bubble the same way a spoken one does.
        # Pause wake detection for the duration — unlike the voice path (which
        # blocks the detection loop for free by awaiting on_wake end-to-end),
        # nothing here would otherwise stop the detector scoring audio — and
        # possibly false-triggering on RAW's own TTS — while a typed command
        # is still being planned/executed.
        wake_detector.pause()
        try:
            await bus.publish(
                Event(
                    type=EventType.TRANSCRIPTION_COMPLETE,
                    payload={"text": text, "confidence": 1.0},
                    source="ui",
                )
            )
            await session.handle_text_command(text)
        except Exception:
            logger.exception("Error during UI text command")
        finally:
            wake_detector.resume()

    async def on_ui_stop() -> None:
        # Mirrors on_ui_approval's wake-detector pause/resume so the click
        # itself can't be mistaken for a fresh wake trigger. tts.stop() cuts
        # audio immediately (the same mechanism VAD interruption already
        # uses); session.stop() cancels whatever turn is in flight and
        # resets conversation state back to IDLE.
        wake_detector.pause()
        try:
            await tts.stop()
            await session.stop()
        except Exception:
            logger.exception("Error during UI stop request")
        finally:
            wake_detector.resume()

    async def on_ui_approval(approval_id: str, granted: bool) -> None:
        # Reuses the exact same yes/no vocabulary voice approval already
        # understands (ApprovalManager.process_response) — the click doesn't
        # need its own parsing path.
        wake_detector.pause()
        try:
            await session.handle_text_command("approve" if granted else "no")
        except Exception:
            logger.exception("Error during UI approval response")
        finally:
            wake_detector.resume()

    ui.set_command_handler(on_ui_command)
    ui.set_approval_handler(on_ui_approval)
    ui.set_stop_handler(on_ui_stop)

    vad.on_interrupted(tts.stop)

    # ── Lifecycle hooks ────────────────────────────────────────────────────────
    lifecycle.on_startup("database", db.initialize)
    lifecycle.on_startup("audit", audit.initialize)
    lifecycle.on_startup("vad", vad.initialize)
    lifecycle.on_startup("tts", tts.initialize)
    lifecycle.on_startup("stt", stt.initialize)
    lifecycle.on_startup("browser_session", browser_session.initialize)
    lifecycle.on_startup("event_bus", bus.start)
    lifecycle.on_startup("ui_server", ui.start)
    lifecycle.on_startup("wake_detector", wake_detector.start)

    lifecycle.on_shutdown("wake_detector", wake_detector.stop)
    lifecycle.on_shutdown("ui_server", ui.stop)
    lifecycle.on_shutdown("event_bus", bus.stop)
    lifecycle.on_shutdown("browser_session", browser_session.close)
    lifecycle.on_shutdown("database", db.close)

    lifecycle.register_signal_handlers()

    # ── Run ────────────────────────────────────────────────────────────────────
    await lifecycle.startup()
    await memory.start_session(workspace_path)

    logger.info("RAW is ready. UI at http://localhost:7333")
    print("\n🎙  RAW is ready.  UI → http://localhost:7333\n")

    try:
        # Keep running until shutdown signal
        while lifecycle.is_running:
            await asyncio.sleep(0.1)
    finally:
        await memory.end_session(session_id)
        await lifecycle.shutdown()


@click.command()
@click.option("--workspace", "-w", default=None, help="Path to your project workspace")
def main(workspace: str | None) -> None:
    """RAW — Voice-controlled AI developer assistant."""
    asyncio.run(run(workspace_path=workspace))


if __name__ == "__main__":
    main()
