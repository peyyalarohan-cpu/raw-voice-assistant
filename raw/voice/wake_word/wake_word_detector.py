"""
RAW Wake Word Detector — OpenWakeWord (free, local, no API key).

OpenWakeWord runs ONNX models on CPU. Two modes:
  1. Custom model: load a trained .onnx file for "Hey RAW"
     → generate one with: python scripts/train_wake_word.py
  2. Built-in model: falls back to "hey_mycroft" as a placeholder
     while the custom model is being trained.

Detection loop runs in a background thread via run_in_executor
to avoid blocking the async event loop.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Callable, Coroutine, Any, Optional

import numpy as np
import sounddevice as sd
from pathlib import Path as _Path  # avoid shadowing Optional[Path] param

try:  # high-quality resampler for the native-rate fallback path (optional)
    import soxr
except ImportError:  # pragma: no cover - environment dependent
    soxr = None

logger = logging.getLogger(__name__)

WakeCallback = Callable[[], Coroutine[Any, Any, None]]

# Audio config expected by OpenWakeWord
SAMPLE_RATE = 16000
CHUNK_DURATION_MS = 80          # 80ms chunks — OWW's recommended frame size
CHUNK_SIZE = int(SAMPLE_RATE * CHUNK_DURATION_MS / 1000)  # 1280 samples

# Built-in OWW model to use as fallback while "hey raw" model is being trained
# "alexa" is the most reliably available pre-trained OWW model
BUILTIN_FALLBACK_MODEL = "alexa"


class WakeWordDetector:
    """
    Always-on wake word detector using OpenWakeWord.

    Usage:
      detector = WakeWordDetector(
          model_path=Path("scripts/hey_raw.onnx"),  # optional custom model
          sensitivity=0.5,
          on_wake=my_async_callback,
      )
      await detector.start()
      # ... runs in background ...
      await detector.stop()
    """

    def __init__(
        self,
        model_path: Optional[Path] = None,
        sensitivity: float = 0.5,
        on_wake: Optional[WakeCallback] = None,
        trigger_frames: int = 1,
        builtin_model: str = BUILTIN_FALLBACK_MODEL,
    ) -> None:
        self._model_path = model_path
        self._sensitivity = sensitivity
        self._on_wake = on_wake
        # Pretrained OWW model name to use when no custom model_path is given.
        self._builtin_model = builtin_model or BUILTIN_FALLBACK_MODEL
        # Consecutive above-threshold frames required to fire (debounce). >1 rejects
        # single-frame noise spikes; a real wake word sustains a high score.
        self._trigger_frames = max(1, trigger_frames)
        self._consecutive_hits = 0
        # Set whenever inference stops for a while (a wake fired, or pause()).
        # See _rearm() — OWW's scoring window has to be cleared before the next
        # prediction or the stale wake word in it re-triggers immediately.
        self._needs_rearm = False
        self._oww: Optional[Any] = None
        self._audio_queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=128)
        self._sd_stream: Optional[Any] = None
        self._running = False
        self._paused = False
        self._model_name: str = ""
        # Rate we actually opened the mic at; if != 16 kHz we resample per chunk.
        self._capture_rate: int = SAMPLE_RATE
        self._needs_resample: bool = False

    def set_callback(self, callback: WakeCallback) -> None:
        self._on_wake = callback

    def pause(self) -> None:
        """Stop running inference/logging until resume(), without closing the
        mic stream — used while a command (voice or text) is being processed
        so RAW doesn't re-trigger on its own TTS or on ambient noise."""
        self._paused = True
        self._needs_rearm = True  # inference stops here; window goes stale
        logger.info("Wake word detection paused (command in progress)")

    def resume(self) -> None:
        """Re-arm detection after pause(). Clears any partial debounce state
        so a stale hit from just before the pause can't combine with a fresh
        one right after to cause an immediate false trigger."""
        self._paused = False
        self._consecutive_hits = 0
        logger.info("Wake word detection resumed")

    async def start(self) -> None:
        loop = asyncio.get_event_loop()

        # Load OpenWakeWord model in thread executor (blocking I/O)
        self._oww, self._model_name = await loop.run_in_executor(
            None, self._load_model
        )

        self._running = True

        # sounddevice callback — called from a background thread by the driver.
        # OWW requires int16 PCM at 16 kHz; if we had to open the device at a
        # different rate, resample here before handing audio to the loop.
        def _sd_callback(indata: np.ndarray, frames: int, time: Any, status: Any) -> None:
            if status:
                logger.debug("sounddevice status: %s", status)
            chunk = indata[:, 0].copy()  # (frames, 1) int16 → 1-D
            if self._needs_resample:
                chunk = self._resample_to_16k(chunk)
            # Enqueue on the loop thread; drop-oldest if full so a long-running
            # command (e.g. Claude executing) can't back the queue up and spam
            # QueueFull from the audio thread.
            loop.call_soon_threadsafe(self._enqueue_audio, chunk)

        self._sd_stream = self._open_input_stream(_sd_callback)
        asyncio.create_task(self._detection_loop(), name="wake_word_detector")
        logger.info("Wake word detector started — model: '%s'", self._model_name)

    def _open_input_stream(self, callback: Callable[..., None]) -> Any:
        """Open the microphone, trying several strategies in reliability order.

        Windows' default host API (MME) frequently refuses non-native rates like
        16 kHz ("Unanticipated host error"), so prefer WASAPI with automatic
        format conversion, then fall back to capturing at the device's native
        rate and resampling in software. Raises a RuntimeError with actionable
        guidance if every strategy fails.
        """
        last_err: Optional[Exception] = None
        for label, device, rate, extra in self._candidate_configs():
            blocksize = int(rate * CHUNK_DURATION_MS / 1000)
            try:
                stream = sd.InputStream(
                    samplerate=rate,
                    channels=1,
                    dtype="int16",
                    blocksize=blocksize,
                    callback=callback,
                    device=device,
                    extra_settings=extra,
                )
                stream.start()
                self._capture_rate = rate
                self._needs_resample = rate != SAMPLE_RATE
                logger.info(
                    "Microphone opened via %s (rate=%d Hz%s)",
                    label,
                    rate,
                    ", resampling to 16 kHz" if self._needs_resample else "",
                )
                return stream
            except Exception as e:  # try the next strategy
                last_err = e
                logger.warning("Mic open failed [%s]: %s", label, e)

        raise RuntimeError(self._mic_error_message(last_err)) from last_err

    def _candidate_configs(self) -> list[tuple[str, Optional[int], int, Any]]:
        """Build the ordered list of (label, device, samplerate, extra_settings)."""
        configs: list[tuple[str, Optional[int], int, Any]] = []

        wasapi_dev = self._wasapi_input_device()
        wasapi_convert = None
        if wasapi_dev is not None:
            try:
                wasapi_convert = sd.WasapiSettings(auto_convert=True)
            except Exception:
                wasapi_convert = None

        # 1) WASAPI @ 16 kHz with automatic conversion — most reliable on Windows.
        if wasapi_dev is not None and wasapi_convert is not None:
            configs.append(("WASAPI 16 kHz", wasapi_dev, SAMPLE_RATE, wasapi_convert))
        # 2) Whatever the system default device is, at 16 kHz (works on Linux/mac).
        configs.append(("default device 16 kHz", None, SAMPLE_RATE, None))
        # 3) WASAPI at the device's native rate, resampled in software.
        if wasapi_dev is not None and wasapi_convert is not None:
            configs.append(
                ("WASAPI native rate", wasapi_dev, self._device_rate(wasapi_dev), wasapi_convert)
            )
        # 4) Default device at its native rate, resampled in software.
        configs.append(("default device native rate", None, self._device_rate(None), None))
        return configs

    @staticmethod
    def _wasapi_input_device() -> Optional[int]:
        try:
            for host in sd.query_hostapis():
                if "WASAPI" in host.get("name", ""):
                    dev = host.get("default_input_device", -1)
                    return dev if dev is not None and dev >= 0 else None
        except Exception:
            pass
        return None

    @staticmethod
    def _device_rate(device: Optional[int]) -> int:
        try:
            info = sd.query_devices(device, kind="input") if device is None \
                else sd.query_devices(device)
            rate = int(info.get("default_samplerate", 48000))
            return rate if rate > 0 else 48000
        except Exception:
            return 48000

    def _resample_to_16k(self, chunk: np.ndarray) -> np.ndarray:
        """Resample an int16 chunk from the capture rate down to 16 kHz."""
        if self._capture_rate == SAMPLE_RATE or chunk.size == 0:
            return chunk
        if soxr is not None:
            out = soxr.resample(chunk.astype(np.float32), self._capture_rate, SAMPLE_RATE)
            return np.clip(out, -32768, 32767).astype(np.int16)
        # numpy-only linear-interpolation fallback.
        n_out = max(1, int(round(len(chunk) * SAMPLE_RATE / self._capture_rate)))
        x_old = np.linspace(0.0, 1.0, num=len(chunk), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, chunk.astype(np.float32)).astype(np.int16)

    @staticmethod
    def _mic_error_message(last_err: Optional[Exception]) -> str:
        try:
            inputs = [
                f"  [{i}] {d['name']}"
                for i, d in enumerate(sd.query_devices())
                if d.get("max_input_channels", 0) > 0
            ]
        except Exception:
            inputs = []
        return (
            f"Could not open any microphone input stream (last error: {last_err}).\n"
            "Things to check:\n"
            "  1. Windows Settings → Privacy & security → Microphone: turn ON both "
            "'Microphone access' and 'Let desktop apps access your microphone'.\n"
            "  2. Plug in a mic and set it as the default input "
            "(Settings → System → Sound → Input).\n"
            "  3. Close other apps that may hold the mic exclusively "
            "(Zoom, Teams, Discord, browser tabs).\n"
            "  4. End any leftover 'raw'/'python' processes from a crashed run, then retry.\n"
            "Detected input devices:\n" + ("\n".join(inputs) if inputs else "  (none found)")
        )

    async def stop(self) -> None:
        self._running = False
        if self._sd_stream:
            self._sd_stream.stop()
            self._sd_stream.close()
        logger.info("Wake word detector stopped")

    async def _rearm(self) -> None:
        """Clear every trace of a detection/pause gap before inference resumes.

        OWW scores the last 16 embedding frames — roughly 1.28 s of audio that
        was actually passed to predict(). While on_wake() runs the whole turn
        (or while paused) nothing is fed, so that window stays frozen with the
        wake word still inside it and the very next chunk re-fires at ~0.95,
        with nobody having spoken. Only fed audio advances the window, so a
        wall-clock cooldown cannot flush it — reset() has to.

        Also drops audio captured during the gap (RAW's own TTS, the user's
        command) so it is never scored.
        """
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        self._consecutive_hits = 0
        if self._oww is not None:
            # reset() re-seeds the embedding buffer by running real inference —
            # keep it off the event loop.
            loop = asyncio.get_event_loop()
            await loop.run_in_executor(None, self._oww.reset)

    def _enqueue_audio(self, chunk: np.ndarray) -> None:
        """Put an audio chunk on the queue, dropping the oldest frame if full.

        Runs on the event loop (scheduled via call_soon_threadsafe from the
        sounddevice thread), so it must never block.
        """
        if self._audio_queue.full():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            self._audio_queue.put_nowait(chunk)
        except asyncio.QueueFull:
            pass

    async def capture_command(
        self,
        vad: Any,
        stt: Any,
        *,
        start_timeout: float = 8.0,
        max_seconds: float = 15.0,
    ) -> tuple[Optional[str], float]:
        """Capture the user's spoken command after the wake word.

        Reuses the wake word detector's microphone stream — this is safe because
        it is only ever called from inside the ``on_wake`` callback, during which
        the detection loop is suspended and nothing else drains the audio queue.

        Audio is fed to ``vad`` (in exact 512-sample frames, which Silero
        requires) for natural end-of-speech detection and to ``stt`` for
        buffering. Returns ``(transcript, confidence)`` or ``(None, 0.0)`` if the
        user said nothing or transcription produced no text.
        """
        # Discard anything already buffered (e.g. the greeting's own echo) so we
        # start listening from a clean slate.
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except asyncio.QueueEmpty:
                break

        vad.reset()
        stt.clear_buffer()

        # Temporarily borrow the VAD's speech callbacks to detect start/end for
        # this capture, then restore whatever was there before.
        done = asyncio.Event()
        started = {"v": False}
        prev_end = vad._on_speech_end
        prev_start = vad._on_speech_start

        async def _on_end() -> None:
            done.set()

        async def _on_start() -> None:
            started["v"] = True

        vad.on_speech_end(_on_end)
        vad.on_speech_start(_on_start)

        vad_frame = int(getattr(vad, "CHUNK_SIZE", 512))
        buffer = np.empty(0, dtype=np.float32)
        total_samples = 0
        logger.info("Listening for command...")

        try:
            while not done.is_set():
                elapsed = total_samples / SAMPLE_RATE
                if elapsed >= max_seconds:
                    break
                if not started["v"] and elapsed >= start_timeout:
                    break
                try:
                    chunk = await asyncio.wait_for(self._audio_queue.get(), timeout=2.0)
                except asyncio.TimeoutError:
                    break  # mic stalled — bail rather than hang

                pcm = chunk.astype(np.float32) / 32768.0  # int16 → float32 [-1, 1]
                total_samples += len(pcm)
                stt.add_audio(pcm)

                buffer = np.concatenate([buffer, pcm]) if buffer.size else pcm
                while len(buffer) >= vad_frame:
                    frame = buffer[:vad_frame]
                    buffer = buffer[vad_frame:]
                    await vad.process_chunk(frame)
                    if done.is_set():
                        break
        finally:
            vad._on_speech_end = prev_end
            vad._on_speech_start = prev_start

        if not started["v"]:
            stt.clear_buffer()
            logger.info("No command heard.")
            return None, 0.0

        result = await stt.transcribe()
        if result is None or not result.text.strip():
            return None, 0.0
        logger.info("Command transcribed (confidence=%.2f): %s", result.confidence, result.text)
        return result.text, result.confidence

    def _load_model(self) -> tuple[Any, str]:
        """Load OWW model — runs in thread executor."""
        import openwakeword
        from openwakeword.model import Model

        if self._model_path and self._model_path.exists():
            # Custom trained .onnx model (takes precedence over builtin_model)
            oww = Model(
                wakeword_models=[str(self._model_path)],
                inference_framework="onnx",
            )
            model_name = self._model_path.stem
            logger.info("Loaded custom wake word model: %s", self._model_path)
            return oww, model_name

        # Download pre-trained models if not already present
        logger.info("Downloading OpenWakeWord pre-trained models (one-time)...")
        try:
            openwakeword.utils.download_models()
        except Exception as e:
            logger.warning("OWW model download failed: %s", e)

        # Find the available wake-word model files in the OWW resources directory,
        # excluding the shared feature models (they are not wake words).
        resources_dir = _Path(openwakeword.__file__).parent / "resources" / "models"
        feature_models = {"embedding_model", "melspectrogram", "silero_vad"}
        available = [
            p for p in sorted(resources_dir.glob("*.onnx")) if p.stem not in feature_models
        ]

        if not available:
            raise RuntimeError(
                "No OpenWakeWord models found after download attempt. "
                "Check your internet connection and retry."
            )

        # Use the configured builtin model (e.g. 'hey_jarvis'); fall back to the
        # module default, then to whatever is available.
        chosen = next(
            (p for p in available if self._builtin_model in p.stem),
            next(
                (p for p in available if BUILTIN_FALLBACK_MODEL in p.stem),
                available[0],
            ),
        )
        model_name = chosen.stem

        oww = Model(
            wakeword_models=[str(chosen)],
            inference_framework="onnx",
        )
        logger.info("Using pretrained wake word model: '%s'", model_name)
        return oww, model_name

    async def _detection_loop(self) -> None:
        loop = asyncio.get_event_loop()
        chunk_count = 0
        while self._running:
            try:
                # Pull chunk from queue (put there by sounddevice callback)
                try:
                    audio_chunk = await asyncio.wait_for(
                        self._audio_queue.get(), timeout=1.0
                    )
                except asyncio.TimeoutError:
                    if chunk_count == 0:
                        logger.warning(
                            "Wake word: no audio chunks received — "
                            "check microphone permissions and default input device"
                        )
                    continue

                if self._paused:
                    # Drop the chunk so the queue doesn't back up while paused,
                    # but skip inference/logging entirely — no scores, no triggers.
                    continue

                if self._needs_rearm:
                    # First chunk after a gap: it was captured during the gap, so
                    # drop it along with the rest and clear OWW's stale window.
                    self._needs_rearm = False
                    await self._rearm()
                    continue

                chunk_count += 1

                # Run OWW prediction in executor (CPU-bound)
                score, prediction = await loop.run_in_executor(
                    None, self._predict_with_score, audio_chunk
                )

                # Log scores every ~5 seconds (5s / 80ms = ~62 chunks) so you
                # can see live scores in the terminal while speaking
                if chunk_count % 62 == 0:
                    logger.info(
                        "Wake word scores (say '%s' to trigger): %s | threshold=%.2f",
                        self._model_name,
                        {k: f"{v:.3f}" for k, v in prediction.items()},
                        self._sensitivity,
                    )

                # Debounce: require `trigger_frames` consecutive above-threshold
                # frames before firing, so a lone noise spike to ~0.99 can't wake
                # RAW. A real wake word holds a high score across several frames.
                if score >= self._sensitivity:
                    self._consecutive_hits += 1
                else:
                    self._consecutive_hits = 0

                if self._consecutive_hits >= self._trigger_frames:
                    logger.info(
                        "Wake word detected! (score=%.3f, %d consecutive frames)",
                        score,
                        self._consecutive_hits,
                    )
                    self._consecutive_hits = 0
                    if self._on_wake:
                        await self._on_wake()
                    # Let the room settle, THEN discard the gap: draining before
                    # the sleep would just re-buffer the next second of audio.
                    await asyncio.sleep(1.0)
                    await self._rearm()

            except Exception:
                logger.exception("Error in wake word detection loop")
                await asyncio.sleep(0.1)

    def _predict_with_score(self, audio_chunk: np.ndarray) -> tuple[float, dict]:
        """Run OWW inference. Returns (best_score, full_prediction_dict)."""
        try:
            prediction = self._oww.predict(audio_chunk)
            if not prediction:
                return 0.0, {}

            # Fix model_name key on first successful prediction
            if self._model_name not in prediction:
                for key in prediction:
                    if self._model_name in key or key in self._model_name:
                        self._model_name = key
                        break
                else:
                    # Use whichever key has the highest score
                    self._model_name = max(prediction, key=lambda k: prediction[k])

            score = float(prediction.get(self._model_name, 0.0))
            return score, prediction
        except Exception as e:
            logger.debug("OWW predict error: %s", e)
            return 0.0, {}
