"""Guards on scripts/train_wake_word.py's clip assembly.

These are the invariants that quietly broke the first trained model: clips of the
wrong length feed the wrong number of embedding frames, end-aligned negatives
leave the other window positions unlearned, and a phrase labelled both positive
and negative makes the boundary unlearnable. Cheap to check, expensive to miss —
the training run itself takes ~10 minutes to tell you.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "scripts"))

train_wake_word = pytest.importorskip("train_wake_word")


def test_clips_are_exactly_one_embedding_window() -> None:
    """32000 samples @ 16 kHz is what yields exactly 16 embedding frames."""
    rng = np.random.default_rng(0)
    phrase = rng.normal(0, 0.1, 12000).astype(np.float32)

    for anywhere in (False, True):
        clip = train_wake_word.place_in_clip(phrase, rng, [], anywhere=anywhere)
        assert clip.shape == (train_wake_word.CLIP_SAMPLES,)
        assert clip.dtype == np.float32
        assert np.abs(clip).max() <= 1.0

    # A phrase longer than the clip must be cropped, not overflow the buffer.
    long_phrase = rng.normal(0, 0.1, train_wake_word.CLIP_SAMPLES * 2).astype(np.float32)
    assert train_wake_word.place_in_clip(long_phrase, rng, []).shape == (
        train_wake_word.CLIP_SAMPLES,
    )


def test_positives_end_align_and_negatives_do_not() -> None:
    """Positives fire just after the wake word; negatives must vary alignment."""
    rng = np.random.default_rng(1)
    phrase = np.ones(4000, dtype=np.float32) * 0.5

    def onset(clip: np.ndarray) -> int:
        return int(np.argmax(np.abs(clip) > 0.25))

    # End-aligned: onset sits in the clip's last third every time.
    for _ in range(20):
        clip = train_wake_word.place_in_clip(phrase, rng, [])
        assert onset(clip) > train_wake_word.CLIP_SAMPLES * 2 // 3

    # anywhere=True: onsets spread out, so negatives get rejected at every
    # window position rather than only the one the training data used.
    onsets = {onset(train_wake_word.place_in_clip(phrase, rng, [], anywhere=True))
              for _ in range(40)}
    assert len(onsets) > 20
    assert min(onsets) < train_wake_word.CLIP_SAMPLES // 3


def test_no_phrase_is_both_positive_and_negative() -> None:
    wake = {p.strip(" ,.").replace("  ", " ") for p in train_wake_word.WAKE_PHRASES}
    negative = set(train_wake_word.NEGATIVE_PHRASES) | set(train_wake_word.NEAR_MISS_PHRASES)
    assert not wake & negative, f"contradictory labels: {wake & negative}"
