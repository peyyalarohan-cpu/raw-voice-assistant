"""
RAW Async Event Bus.
Replaces FastAPI — components communicate via typed events over asyncio queues.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Any, Callable, Coroutine

logger = logging.getLogger(__name__)


class EventType(str, Enum):
    # Wake word
    WAKE_WORD_DETECTED = "wake_word_detected"

    # Voice
    VAD_SPEECH_START = "vad_speech_start"
    VAD_SPEECH_END = "vad_speech_end"
    VAD_INTERRUPTED = "vad_interrupted"

    # STT
    TRANSCRIPTION_PARTIAL = "transcription_partial"
    TRANSCRIPTION_COMPLETE = "transcription_complete"
    TRANSCRIPTION_LOW_CONFIDENCE = "transcription_low_confidence"

    # TTS
    TTS_SPEAK_REQUEST = "tts_speak_request"
    TTS_SPEAK_COMPLETE = "tts_speak_complete"

    # Conversation
    COMMAND_RECEIVED = "command_received"
    CLARIFICATION_NEEDED = "clarification_needed"
    APPROVAL_NEEDED = "approval_needed"
    APPROVAL_GRANTED = "approval_granted"
    APPROVAL_DENIED = "approval_denied"
    APPROVAL_EXPIRED = "approval_expired"

    # Execution
    EXECUTION_STARTED = "execution_started"
    EXECUTION_PROGRESS = "execution_progress"
    EXECUTION_COMPLETE = "execution_complete"
    EXECUTION_FAILED = "execution_failed"

    # State machine
    STATE_CHANGED = "state_changed"

    # System
    SHUTDOWN = "shutdown"
    ERROR = "error"


@dataclass
class Event:
    type: EventType
    payload: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)
    source: str = "unknown"


AsyncHandler = Callable[[Event], Coroutine[Any, Any, None]]


class EventBus:
    """
    Async pub/sub event bus backed by asyncio.Queue.
    Subscribers register handlers; the bus fans out events to all handlers.
    """

    def __init__(self, queue_size: int = 256) -> None:
        self._queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=queue_size)
        self._subscribers: dict[EventType, list[AsyncHandler]] = {}
        self._running = False
        self._task: asyncio.Task[None] | None = None

    def subscribe(self, event_type: EventType, handler: AsyncHandler) -> None:
        self._subscribers.setdefault(event_type, []).append(handler)

    def unsubscribe(self, event_type: EventType, handler: AsyncHandler) -> None:
        handlers = self._subscribers.get(event_type, [])
        if handler in handlers:
            handlers.remove(handler)

    async def publish(self, event: Event) -> None:
        await self._queue.put(event)

    async def publish_nowait(self, event: Event) -> None:
        try:
            self._queue.put_nowait(event)
        except asyncio.QueueFull:
            logger.warning("Event bus queue full — dropping event %s", event.type)

    async def start(self) -> None:
        self._running = True
        self._task = asyncio.create_task(self._dispatch_loop(), name="event_bus")
        logger.info("Event bus started")

    async def stop(self) -> None:
        # Deliberately do NOT set self._running = False here. asyncio.create_task
        # (in start()) schedules _dispatch_loop but doesn't run it immediately,
        # so if _running flipped to False before the loop's very first `while
        # self._running` check, the loop would exit having never called
        # queue.get() even once — silently stranding every event published
        # before stop(), no matter how long before. The SHUTDOWN sentinel is
        # the sole termination signal: since it's enqueued after any prior
        # events (FIFO), the loop is guaranteed to drain everything queued so
        # far before it reaches the sentinel and breaks.
        await self._queue.put(Event(type=EventType.SHUTDOWN, source="event_bus"))
        if self._task:
            await asyncio.wait_for(self._task, timeout=5.0)
        self._running = False
        logger.info("Event bus stopped")

    async def _dispatch_loop(self) -> None:
        while self._running:
            try:
                event = await asyncio.wait_for(self._queue.get(), timeout=1.0)
            except asyncio.TimeoutError:
                continue

            if event.type == EventType.SHUTDOWN:
                break

            handlers = self._subscribers.get(event.type, [])
            for handler in handlers:
                try:
                    await handler(event)
                except Exception:
                    logger.exception("Error in event handler for %s", event.type)

            self._queue.task_done()
