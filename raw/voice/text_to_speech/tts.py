"""
RAW Text-to-Speech — Piper TTS.
Sentence-level streaming + pre-cached common phrases for <300ms latency.
Auto-downloads voice model on first run if not present.
"""
from __future__ import annotations

import asyncio
import logging
import re
import urllib.request
from pathlib import Path
from typing import Optional

import numpy as np
import sounddevice as sd

logger = logging.getLogger(__name__)

# Common responses pre-rendered at startup — zero TTS latency for these
CACHED_PHRASES = [
    "How can I help?",
    "Got it.",
    "Understood.",
    "Approved. Proceeding.",
    "Action cancelled.",
    "Still working on it.",
    "Processing your request.",
    "Almost there.",
    "Beginning now.",
]


class PiperTTS:
    """
    Piper TTS wrapper with sentence-level streaming and phrase cache.
    Each sentence is synthesized and played as soon as it's ready,
    rather than waiting for the full response.
    """

    def __init__(
        self,
        model_name: str = "en_US-lessac-medium",
        sample_rate: int = 22050,
        cache_phrases: bool = True,
    ) -> None:
        self._model_name = model_name
        self._sample_rate = sample_rate
        self._cache_phrases = cache_phrases
        self._voice: Optional[object] = None
        self._phrase_cache: dict[str, np.ndarray] = {}
        self._is_speaking = False

    async def initialize(self) -> None:
        """Load Piper model and pre-cache common phrases."""
        loop = asyncio.get_event_loop()
        self._voice = await loop.run_in_executor(None, self._load_voice)

        if self._cache_phrases:
            for phrase in CACHED_PHRASES:
                audio = await loop.run_in_executor(None, self._synthesize_raw, phrase)
                if audio is not None:
                    self._phrase_cache[phrase.lower().strip()] = audio
            logger.info("TTS: pre-cached %d phrases", len(self._phrase_cache))

        logger.info("Piper TTS initialized with model '%s'", self._model_name)

    def _load_voice(self) -> object:
        from piper.voice import PiperVoice
        model_path = self._ensure_model_downloaded(self._model_name)
        return PiperVoice.load(str(model_path))

    @staticmethod
    def _ensure_model_downloaded(model_name: str) -> Path:
        """
        Download Piper voice model files if not already present.
        Models are cached in ~/.local/share/raw/piper-voices/.
        """
        cache_dir = Path.home() / ".local" / "share" / "raw" / "piper-voices"
        cache_dir.mkdir(parents=True, exist_ok=True)

        onnx_path = cache_dir / f"{model_name}.onnx"
        json_path = cache_dir / f"{model_name}.onnx.json"

        if onnx_path.exists() and json_path.exists():
            return onnx_path

        # Parse model name: en_US-lessac-medium → en/en_US/lessac/medium/
        parts = model_name.split("-")          # ['en_US', 'lessac', 'medium']
        lang_region = parts[0]                 # 'en_US'
        lang = lang_region.split("_")[0]       # 'en'
        speaker = parts[1] if len(parts) > 1 else "lessac"
        quality = parts[2] if len(parts) > 2 else "medium"

        base_url = (
            "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
            f"/{lang}/{lang_region}/{speaker}/{quality}"
        )

        for path, suffix in [(onnx_path, ".onnx"), (json_path, ".onnx.json")]:
            url = f"{base_url}/{model_name}{suffix}"
            logger.info("Downloading Piper model: %s", url)
            try:
                urllib.request.urlretrieve(url, path)
                logger.info("Saved to: %s", path)
            except Exception as e:
                path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Failed to download Piper model from {url}: {e}\n"
                    f"Download manually from https://github.com/rhasspy/piper/releases "
                    f"and place {model_name}.onnx + {model_name}.onnx.json in {cache_dir}"
                ) from e

        return onnx_path

    def _synthesize_raw(self, text: str) -> Optional[np.ndarray]:
        try:
            # Piper's synthesize() yields AudioChunk objects; concatenate their
            # float audio. (The old `synthesize(text, soundfile)` form silently
            # produced no audio against piper-tts >= 1.2.)
            chunks = list(self._voice.synthesize(text))  # type: ignore[attr-defined]
            if not chunks:
                return None
            audio = np.concatenate(
                [c.audio_float_array for c in chunks]
            ).astype(np.float32)
            # Keep playback in sync with the model's actual sample rate.
            self._sample_rate = int(chunks[0].sample_rate)
            return audio
        except Exception as e:
            logger.error("TTS synthesis failed for '%s': %s", text[:40], e)
            return None

    async def speak(self, text: str, cached: bool = False) -> None:
        """
        Speak text aloud. If cached=True and text is in cache, use pre-rendered audio.
        Otherwise synthesize sentence-by-sentence for streaming effect.
        """
        self._is_speaking = True
        try:
            # Check phrase cache first
            key = text.lower().strip()
            if key in self._phrase_cache:
                await self._play(self._phrase_cache[key])
                return

            # Stream sentence by sentence
            sentences = self._split_sentences(text)
            for sentence in sentences:
                sentence = sentence.strip()
                if not sentence:
                    continue
                # Check cache per sentence too
                skey = sentence.lower()
                if skey in self._phrase_cache:
                    audio = self._phrase_cache[skey]
                else:
                    loop = asyncio.get_event_loop()
                    audio = await loop.run_in_executor(None, self._synthesize_raw, sentence)
                if audio is not None:
                    await self._play(audio)
        finally:
            self._is_speaking = False

    async def _play(self, audio: np.ndarray) -> None:
        """Play audio array through default output device."""
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: sd.play(audio, samplerate=self._sample_rate, blocking=True),
        )

    async def stop(self) -> None:
        """Interrupt current playback (for interruption handling)."""
        sd.stop()
        self._is_speaking = False

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """Split text into sentences for streaming TTS."""
        return re.split(r"(?<=[.!?])\s+", text)
