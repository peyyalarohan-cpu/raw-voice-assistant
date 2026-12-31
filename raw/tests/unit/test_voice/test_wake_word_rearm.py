"""Unit tests — WakeWordDetector re-arming after a detection or a pause.

Regression cover for: the wake word fires once legitimately, then auto-fires
from the second time onward with nobody speaking.

Root cause: OpenWakeWord scores the last 16 embedding frames (~1.28 s of audio
actually passed to predict()). on_wake() runs the entire conversation turn, and
pause() suspends inference for the whole of a typed command — during both,
nothing is fed to predict(), so that window stays frozen with the wake word
still in it. The next chunk scored against it comes back ~0.95 and re-fires.
Only fed audio advances the window, so the old `asyncio.sleep(1.0)` cooldown
could never flush it; OWW's reset() has to.
"""
from __future__ import annotations

import asyncio
import contextlib

import numpy as np

from raw.voice.wake_word.wake_word_detector import WakeWordDetector


class FakeOWW:
    """Stands in for openwakeword.model.Model, recording reset() calls."""

    def __init__(self) -> None:
        self.resets = 0

    def reset(self) -> None:
        self.resets += 1


def _detector(**kw) -> tuple[WakeWordDetector, FakeOWW]:
    det = WakeWordDetector(**kw)
    oww = FakeOWW()
    det._oww = oww
    return det, oww


async def test_rearm_clears_oww_window_and_queued_gap_audio():
    det, oww = _detector()
    for _ in range(5):
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
    det._consecutive_hits = 3

    await det._rearm()

    assert oww.resets == 1, "OWW's stale scoring window must be reset"
    assert det._audio_queue.empty(), "audio captured during the gap must be dropped"
    assert det._consecutive_hits == 0


async def test_wake_does_not_refire_on_stale_window_after_the_turn():
    """The reported bug: first wake is real, the second fires by itself.

    predict() is pinned above threshold to emulate OWW still scoring the frozen
    window that holds the wake word. Without a reset the detector fires again
    and again off that stale state; with one, the model is re-armed first.
    """
    det, oww = _detector(trigger_frames=1, sensitivity=0.5)
    det._predict_with_score = lambda chunk: (0.95, {"hey_raw": 0.95})
    wakes = 0

    async def on_wake() -> None:
        nonlocal wakes
        wakes += 1

    det.set_callback(on_wake)
    det._running = True
    loop_task = asyncio.create_task(det._detection_loop())
    try:
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        # The 1 s settle after firing gates any second wake; well before it
        # elapses the model must already be scheduled for a reset.
        await asyncio.sleep(0.2)
        assert wakes == 1, "expected exactly one wake from one wake word"

        # Past the cooldown, the model has to have been re-armed before the
        # detector is allowed to score anything again.
        await asyncio.sleep(1.1)
        assert oww.resets >= 1, "stale OWW window was never reset after the wake"
    finally:
        det._running = False
        loop_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await loop_task


async def test_pause_marks_the_model_stale_and_loop_rearms_on_resume():
    """The typed-command path (main.py's on_ui_command) pauses instead of
    blocking the loop, but freezes the same window."""
    det, oww = _detector(trigger_frames=1, sensitivity=0.5)
    predicted: list[np.ndarray] = []
    det._predict_with_score = lambda chunk: (predicted.append(chunk), (0.0, {}))[1]
    det._running = True
    loop_task = asyncio.create_task(det._detection_loop())
    try:
        det.pause()
        assert det._needs_rearm is True
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        await asyncio.sleep(0.05)
        assert oww.resets == 0, "no reset while still paused — nothing is scoring yet"

        det.resume()
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        await asyncio.sleep(0.1)
        assert oww.resets == 1, "resume must re-arm before scoring resumes"
        assert not predicted, "the chunk captured during the pause must not be scored"

        # Fresh audio after the re-arm is scored normally.
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        await asyncio.sleep(0.1)
        assert predicted, "detection must resume on post-rearm audio"
        assert oww.resets == 1, "re-arm happens once per gap, not per chunk"
    finally:
        det._running = False
        loop_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await loop_task
