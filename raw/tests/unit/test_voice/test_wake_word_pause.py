"""Unit tests — WakeWordDetector.pause()/resume().

While a command is being processed (voice or text), the detector must stop
running inference and stop firing on_wake — without tearing down the mic
stream, since command processing can take much longer than a quick pause.
"""
from __future__ import annotations

import asyncio
import contextlib

import numpy as np

from raw.voice.wake_word.wake_word_detector import WakeWordDetector


async def test_paused_detector_skips_inference_and_does_not_trigger():
    det = WakeWordDetector(trigger_frames=1, sensitivity=0.5)
    calls: list[np.ndarray] = []
    det._predict_with_score = lambda chunk: (calls.append(chunk), (0.99, {"x": 0.99}))[1]
    woke = asyncio.Event()

    async def on_wake() -> None:
        woke.set()

    det.set_callback(on_wake)
    det._running = True
    loop_task = asyncio.create_task(det._detection_loop())
    try:
        det.pause()
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        await asyncio.sleep(0.05)

        assert not calls, "predict should not run while paused"
        assert not woke.is_set(), "on_wake must not fire while paused"

        det.resume()
        # The first chunk after a pause was captured during the pause, so it is
        # dropped while the detector re-arms (see test_wake_word_rearm.py);
        # detection resumes on the audio after it.
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        await asyncio.sleep(0.05)
        det._enqueue_audio(np.ones(1280, dtype=np.int16))
        await asyncio.wait_for(woke.wait(), timeout=1.0)
        assert calls, "predict should run again after resume"
    finally:
        det._running = False
        loop_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await loop_task


def test_resume_resets_stale_consecutive_hits():
    """A hit counted right before pause shouldn't combine with one right after
    resume to fire on a single fresh frame (debounce must not leak across a
    pause boundary)."""
    det = WakeWordDetector(trigger_frames=2)
    det._consecutive_hits = 1
    det.pause()
    det.resume()
    assert det._consecutive_hits == 0
