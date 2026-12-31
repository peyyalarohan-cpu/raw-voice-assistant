"""
RAW Speech-to-Text — Faster Whisper.
Streaming local transcription with confidence scoring.
"""
from __future__ import annotations

import asyncio
import logging
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf

logger = logging.getLogger(__name__)


@dataclass
class TranscriptionResult:
    text: str
    confidence: float
    language: str = "en"
    is_partial: bool = False


class FasterWhisperSTT:
    """
    Faster Whisper STT wrapper.
    Buffers audio during speech, transcribes on speech_end.
    """

    def __init__(
        self,
        model_name: str = "base.en",
        device: str = "cpu",
        language: str = "en",
        confidence_threshold: float = 0.65,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._language = language
        self._confidence_threshold = confidence_threshold
        self._model: Optional[object] = None
        self._audio_buffer: list[np.ndarray] = []
        self._sample_rate = 16000

    async def initialize(self) -> None:
        """Load the Whisper model in a thread executor."""
        loop = asyncio.get_event_loop()
        self._model = await loop.run_in_executor(None, self._load_model)
        logger.info("Faster Whisper model '%s' loaded on %s", self._model_name, self._device)

    def _load_model(self) -> object:
        from faster_whisper import WhisperModel
        return WhisperModel(self._model_name, device=self._device, compute_type="int8")

    def add_audio(self, chunk: np.ndarray) -> None:
        """Buffer an audio chunk during speech."""
        self._audio_buffer.append(chunk)

    def clear_buffer(self) -> None:
        self._audio_buffer.clear()

    async def transcribe(self) -> Optional[TranscriptionResult]:
        """Transcribe the buffered audio and clear the buffer."""
        if not self._audio_buffer or self._model is None:
            return None

        audio = np.concatenate(self._audio_buffer)
        self._audio_buffer.clear()

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(None, self._run_transcription, audio)
        return result

    def _run_transcription(self, audio: np.ndarray) -> Optional[TranscriptionResult]:
        try:
            segments, info = self._model.transcribe(  # type: ignore
                audio,
                language=self._language,
                beam_size=5,
                vad_filter=True,
            )
            text_parts = []
            avg_logprob_sum = 0.0
            seg_count = 0
            for segment in segments:
                text_parts.append(segment.text.strip())
                avg_logprob_sum += segment.avg_logprob
                seg_count += 1

            if not text_parts:
                return None

            text = " ".join(text_parts)
            # Convert avg_logprob (negative) to a 0-1 confidence score
            avg_logprob = avg_logprob_sum / seg_count if seg_count > 0 else -1.0
            confidence = max(0.0, min(1.0, 1.0 + avg_logprob))

            return TranscriptionResult(
                text=text,
                confidence=confidence,
                language=info.language,
            )
        except Exception as e:
            logger.error("Transcription failed: %s", e)
            return None
