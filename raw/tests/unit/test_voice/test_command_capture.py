"""Unit tests — WakeWordDetector.capture_command (no real mic/models).

Exercises the command-capture pump that feeds VAD + STT after the wake word,
using fakes so the audio maths (int16 → float32, exact 512-sample VAD framing,
end-of-speech termination) is verified deterministically.
"""
from __future__ import annotations

import asyncio

import numpy as np
import pytest

from raw.voice.speech_to_text.stt import TranscriptionResult
from raw.voice.wake_word.wake_word_detector import WakeWordDetector


class FakeVAD:
    """Fires speech_start on the first frame and speech_end after ``end_after``."""

    CHUNK_SIZE = 512

    def __init__(self, end_after: int | None = 4) -> None:
        self._end_after = end_after
        self.frames: list[np.ndarray] = []
        self._on_speech_start = None
        self._on_speech_end = None
        self.reset_called = False

    def on_speech_start(self, cb):
        self._on_speech_start = cb

    def on_speech_end(self, cb):
        self._on_speech_end = cb

    def reset(self):
        self.reset_called = True

    async def process_chunk(self, frame, is_speaking: bool = False):
        # Every frame handed to the VAD must be exactly 512 samples.
        assert frame.shape[0] == self.CHUNK_SIZE
        assert frame.dtype == np.float32
        self.frames.append(frame)
        if self._end_after is None:
            return  # models pure silence — never reports any speech
        if len(self.frames) == 1 and self._on_speech_start:
            await self._on_speech_start()
        if len(self.frames) == self._end_after and self._on_speech_end:
            await self._on_speech_end()


class FakeSTT:
    def __init__(self, result: TranscriptionResult | None) -> None:
        self._result = result
        self.buffer: list[np.ndarray] = []
        self.cleared = 0

    def add_audio(self, chunk):
        self.buffer.append(chunk)

    def clear_buffer(self):
        self.buffer.clear()
        self.cleared += 1

    async def transcribe(self):
        return self._result


async def _feed(detector: WakeWordDetector, n_chunks: int, chunk_samples: int = 1280):
    """Stream int16 chunks onto the queue over time, as the mic thread would.

    capture_command drains any stale audio first (the greeting's echo), so the
    real command audio must arrive *after* capture starts — hence a concurrent
    feeder rather than a one-shot preload.
    """
    for _ in range(n_chunks):
        detector._enqueue_audio((np.ones(chunk_samples) * 5000).astype(np.int16))
        await asyncio.sleep(0.005)


async def test_capture_returns_transcript_on_speech_end():
    det = WakeWordDetector()
    vad = FakeVAD(end_after=4)
    stt = FakeSTT(TranscriptionResult(text="commit my changes", confidence=0.91))

    feeder = asyncio.create_task(_feed(det, n_chunks=8))
    text, conf = await det.capture_command(vad, stt, start_timeout=8.0, max_seconds=15.0)
    await feeder

    assert text == "commit my changes"
    assert conf == pytest.approx(0.91)
    assert vad.reset_called
    # int16 5000 → float32 ≈ 0.1526; STT must receive float32 in [-1, 1].
    assert stt.buffer, "STT should have received audio"
    fed = stt.buffer[0]
    assert fed.dtype == np.float32
    assert abs(float(fed[0]) - 5000 / 32768.0) < 1e-4


async def test_capture_returns_none_when_no_speech():
    det = WakeWordDetector()
    vad = FakeVAD(end_after=None)  # never reports speech
    stt = FakeSTT(TranscriptionResult(text="should not be used", confidence=1.0))

    feeder = asyncio.create_task(_feed(det, n_chunks=10))
    text, conf = await det.capture_command(vad, stt, start_timeout=0.3, max_seconds=15.0)
    await feeder

    assert text is None
    assert conf == 0.0


async def test_capture_returns_none_on_empty_transcription():
    det = WakeWordDetector()
    vad = FakeVAD(end_after=3)
    stt = FakeSTT(TranscriptionResult(text="   ", confidence=0.8))  # whitespace only

    feeder = asyncio.create_task(_feed(det, n_chunks=8))
    text, _ = await det.capture_command(vad, stt)
    await feeder
    assert text is None


def test_resample_downsamples_to_16k():
    """A native-rate chunk is resampled to 16 kHz int16 (the mic-open fallback)."""
    det = WakeWordDetector()
    det._capture_rate = 48000  # e.g. a WASAPI device's native rate
    chunk = (np.sin(np.linspace(0, 40 * np.pi, 3840)) * 10000).astype(np.int16)  # 80ms
    out = det._resample_to_16k(chunk)
    assert out.dtype == np.int16
    assert 1270 <= len(out) <= 1290  # ~1280 samples (80ms @ 16 kHz)


def test_resample_passthrough_at_16k():
    det = WakeWordDetector()  # default capture rate is already 16 kHz
    chunk = np.ones(1280, dtype=np.int16)
    assert det._resample_to_16k(chunk) is chunk


def test_candidate_configs_end_with_native_fallback():
    cfgs = WakeWordDetector()._candidate_configs()
    labels = [c[0] for c in cfgs]
    assert "default device 16 kHz" in labels
    assert labels[-1] == "default device native rate"  # always a last-resort path
