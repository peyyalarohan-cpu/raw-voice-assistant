"""
RAW Voice Activity Detection — Silero VAD.
Detects speech start/end and interruptions.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Callable, Coroutine, Any, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

SpeechCallback = Callable[[], Coroutine[Any, Any, None]]


class SileroVAD:
    """
    Silero VAD wrapper for speech detection.
    Emits callbacks on speech_start, speech_end, and interruption.
    """

    SAMPLE_RATE = 16000
    CHUNK_SIZE = 512  # samples per chunk at 16kHz

    def __init__(
        self,
        threshold: float = 0.5,
        silence_duration_ms: int = 800,
        min_speech_duration_ms: int = 250,
    ) -> None:
        self._threshold = threshold
        self._silence_ms = silence_duration_ms
        self._min_speech_ms = min_speech_duration_ms
        self._model: Optional[Any] = None
        self._utils: Optional[Any] = None
        self._in_speech = False
        self._speech_start_frame = 0
        self._silence_frames = 0
        self._frame_count = 0
        self._on_speech_start: Optional[SpeechCallback] = None
        self._on_speech_end: Optional[SpeechCallback] = None
        self._on_interrupted: Optional[SpeechCallback] = None

    def on_speech_start(self, cb: SpeechCallback) -> None:
        self._on_speech_start = cb

    def on_speech_end(self, cb: SpeechCallback) -> None:
        self._on_speech_end = cb

    def on_interrupted(self, cb: SpeechCallback) -> None:
        self._on_interrupted = cb

    def reset(self) -> None:
        """Reset speech-tracking state before a fresh capture."""
        self._in_speech = False
        self._speech_start_frame = 0
        self._silence_frames = 0
        self._frame_count = 0

    async def initialize(self) -> None:
        """Load Silero VAD model (torch hub)."""
        loop = asyncio.get_event_loop()
        self._model, self._utils = await loop.run_in_executor(
            None,
            lambda: torch.hub.load(
                repo_or_dir="snakers4/silero-vad",
                model="silero_vad",
                force_reload=False,
                onnx=False,
            ),
        )
        logger.info("Silero VAD initialized")

    async def process_chunk(self, audio_chunk: np.ndarray, is_speaking: bool = False) -> None:
        """
        Process a chunk of audio. Emits events on transitions.
        is_speaking=True means RAW is currently playing TTS (for interruption detection).
        """
        if self._model is None:
            return

        self._frame_count += 1
        tensor = torch.from_numpy(audio_chunk.astype(np.float32))
        confidence = self._model(tensor, self.SAMPLE_RATE).item()
        speech_detected = confidence >= self._threshold

        # Interruption detection: user speaks while RAW is talking
        if is_speaking and speech_detected:
            if self._on_interrupted:
                await self._on_interrupted()
            return

        frames_per_ms = self.SAMPLE_RATE / 1000 / self.CHUNK_SIZE
        silence_threshold_frames = int(self._silence_ms * frames_per_ms)
        min_speech_frames = int(self._min_speech_ms * frames_per_ms)

        if speech_detected:
            if not self._in_speech:
                self._in_speech = True
                self._speech_start_frame = self._frame_count
                if self._on_speech_start:
                    await self._on_speech_start()
            self._silence_frames = 0
        else:
            if self._in_speech:
                self._silence_frames += 1
                if self._silence_frames >= silence_threshold_frames:
                    speech_duration_frames = self._frame_count - self._speech_start_frame
                    self._in_speech = False
                    self._silence_frames = 0
                    if speech_duration_frames >= min_speech_frames:
                        if self._on_speech_end:
                            await self._on_speech_end()
