"""
RAW — "Hey RAW" Wake Word Model Trainer (OpenWakeWord-compatible)

Trains a custom OpenWakeWord model for the phrase "Hey RAW" and exports an ONNX
file that RAW's WakeWordDetector loads directly.

Usage:
    python scripts/train_wake_word.py                 # train (synthetic only)
    python scripts/train_wake_word.py --record 25     # record real "Hey RAW" samples
    python scripts/train_wake_word.py --record-noise 60  # record 60s of room noise
    python scripts/train_wake_word.py                 # retrain, now using both

Output:
    scripts/hey_raw.onnx   ← point voice.wake_word.model_path here in config
    …and a recommended `sensitivity` printed at the end. Set it in default.yaml.

Recording ~25 real samples of your own voice plus a minute of your room's
ambience is by far the biggest accuracy win — synthetic speech alone teaches the
model one TTS voice against digital silence, which is why the first model scored
real wakes and room noise about the same. Real clips are optional but strongly
recommended, and they are mixed in automatically once present.

How it works (the real OpenWakeWord pipeline, not a standalone classifier):
    1. Render "Hey RAW" (positives) and many other phrases, near-misses,
       truncated wake words, silence and noise (negatives) with Piper TTS across
       SEVERAL speaker voices — offline, cross-platform. Any real recordings in
       scripts/wake_samples/ and scripts/noise_samples/ are folded in, with the
       room recordings used as the background bed under positives.
    2. Every clip is fixed to exactly 2.0 s (32000 samples @ 16 kHz), which
       yields exactly one 16-frame embedding window.
    3. Each clip is featurised through OpenWakeWord's shared melspectrogram +
       embedding models (openwakeword.utils.AudioFeatures.embed_clips) into a
       (16, 96) embedding — the SAME features the detector computes at runtime.
    4. A small torch classifier is trained on those embeddings (minibatch SGD,
       early-stopped on a validation split) and exported to ONNX with OWW's exact
       contract: input [batch, 16, 96] -> output [batch, 1] (one sigmoid score),
       identical to the shipped hey_jarvis model.
    5. A held-out set of clips — never trained on — is streamed through the real
       openwakeword.Model to measure what the detector will actually see, and the
       threshold is recommended from those streamed scores.

Requirements: torch, librosa, piper-tts, openwakeword, sounddevice, soundfile
(all already RAW deps or pulled in by `pip install -e '.[dev]'`). No GPU.
Runtime: ~5-10 minutes on CPU (plus a one-time Piper voice download).
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
logger = logging.getLogger(__name__)

SCRIPTS_DIR = Path(__file__).parent
OUTPUT_PATH = SCRIPTS_DIR / "hey_raw.onnx"
WAKE_SAMPLES_DIR = SCRIPTS_DIR / "wake_samples"    # real "Hey RAW" recordings
NOISE_SAMPLES_DIR = SCRIPTS_DIR / "noise_samples"  # real room ambience

# Piper voices used for synthetic speech. Multiple speakers is the point: one
# voice teaches the model that speaker, not the phrase. Voices that fail to
# download are skipped, so this list can be trimmed or extended freely.
PIPER_MODELS = [
    "en_US-lessac-medium",
    "en_US-ryan-medium",
    "en_US-amy-medium",
    "en_US-joe-medium",
    "en_US-hfc_female-medium",
    "en_US-hfc_male-medium",
    "en_GB-alan-medium",
    "en_GB-jenny_dioco-medium",
]

# ── Audio / feature geometry (fixed by OpenWakeWord) ─────────────────────────
SAMPLE_RATE = 16000
CLIP_SECONDS = 2.0
CLIP_SAMPLES = int(SAMPLE_RATE * CLIP_SECONDS)  # 32000 -> exactly 16 embedding frames
EMB_FRAMES = 16
EMB_DIM = 96

# ── Phrase inventory ─────────────────────────────────────────────────────────
# Only genuine pronunciations of the phrase. Do NOT add spelled-out ("hey r a w")
# or approximate ("hey raa") variants: the first is a different utterance
# entirely, and the second is indistinguishable from the "hey rah" near-miss
# NEGATIVE below — labelling both makes the boundary unlearnable and the model
# comes out loose, firing on unrelated speech. Variety comes from the 8 speaker
# voices, 5 speaking rates and augmentation, not from bending the phrase.
WAKE_PHRASES = [
    "hey raw",
    "hey, raw",
    "hey raw.",
    "hey  raw",
]

# General non-wake speech.
NEGATIVE_PHRASES = [
    "hello there", "start coding", "open the file", "review this code",
    "git status", "run the tests", "how are you", "good morning",
    "what time is it", "play some music", "hey siri", "okay google",
    "commit the changes", "show me the diff", "create a branch",
    "let me think about it", "that sounds good", "no problem",
    "thanks a lot", "see you later", "the weather is nice", "read the logs",
]

# Near-misses — phonetically close to "hey raw"; teaching the model to reject
# these is what keeps it from firing on partial/similar speech.
# ("hey rah" was here and had to go — it is the wake word, not a near-miss.)
NEAR_MISS_PHRASES = [
    "hey", "raw", "hey ray", "hey rob", "hey ron", "hey rome",
    "hey rae", "hey brah", "hey ross", "a raw", "hey draw", "hey rawr",
]

# length_scale > 1.0 = slower speech, < 1.0 = faster.
WAKE_LENGTH_SCALES = [0.8, 0.95, 1.1, 1.25, 1.4]
NEG_LENGTH_SCALES = [0.9, 1.1, 1.3]

N_POSITIVE = 900
N_NEGATIVE = 2700          # negatives should outnumber positives for a usable threshold
NOISE_NEG_FRACTION = 0.25  # share of negatives that are pure silence / room noise
PARTIAL_NEG_FRACTION = 0.15  # share that are truncated wake words ("hey ra…")
N_STREAM_EVAL = 50         # clips per class held out for the streamed self-check

VAL_FRACTION = 0.15
EPOCHS = 400
BATCH_SIZE = 64
PATIENCE = 50              # epochs without val-loss improvement before stopping


# ── Synthetic speech (Piper) ─────────────────────────────────────────────────

def load_piper_voices() -> list[object]:
    """Load every available Piper voice, reusing RAW's model download/cache."""
    try:
        from piper.voice import PiperVoice
    except ImportError:
        logger.error("Install: pip install piper-tts")
        sys.exit(1)
    from raw.voice.text_to_speech.tts import PiperTTS

    voices: list[object] = []
    for name in PIPER_MODELS:
        try:
            model_path = PiperTTS._ensure_model_downloaded(name)
            voices.append(PiperVoice.load(str(model_path)))
            logger.info("  voice ready: %s", name)
        except Exception as e:  # a missing/renamed voice must not kill the run
            logger.warning("  voice skipped: %s (%s)", name, e)

    if not voices:
        logger.error("No Piper voices could be loaded — check your connection.")
        sys.exit(1)
    logger.info("Loaded %d/%d Piper voices", len(voices), len(PIPER_MODELS))
    return voices


def piper_render(
    voice: object, text: str, length_scale: float, rng: np.random.Generator,
) -> np.ndarray:
    """Synthesize `text` with Piper; return mono float32 audio resampled to 16 kHz."""
    import librosa
    from piper.config import SynthesisConfig

    cfg = SynthesisConfig(
        length_scale=length_scale,
        noise_scale=float(rng.uniform(0.5, 0.9)),
        noise_w_scale=float(rng.uniform(0.6, 1.0)),
        normalize_audio=True,
    )
    chunks = list(voice.synthesize(text, cfg))  # type: ignore[attr-defined]
    if not chunks:
        raise RuntimeError(f"Piper produced no audio for {text!r}")
    audio = np.concatenate([c.audio_float_array for c in chunks]).astype(np.float32)
    sr = int(chunks[0].sample_rate)
    if sr != SAMPLE_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLE_RATE)
    return audio.astype(np.float32)


# ── Real recordings (optional but the biggest accuracy win) ───────────────────

def load_real_phrases(directory: Path) -> list[np.ndarray]:
    """Load + silence-trim every .wav in `directory` as 16 kHz mono phrase audio."""
    import librosa

    out: list[np.ndarray] = []
    for path in sorted(directory.glob("*.wav")):
        try:
            y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
            y, _ = librosa.effects.trim(y, top_db=30)
            if len(y) > 0.1 * SAMPLE_RATE:
                out.append(y.astype(np.float32))
        except Exception as e:
            logger.warning("  could not read %s: %s", path.name, e)
    return out


def load_noise_beds(directory: Path) -> list[np.ndarray]:
    """Load room-ambience recordings whole (untrimmed) for use as background."""
    import librosa

    beds: list[np.ndarray] = []
    for path in sorted(directory.glob("*.wav")):
        try:
            y, _ = librosa.load(str(path), sr=SAMPLE_RATE, mono=True)
            if len(y) >= CLIP_SAMPLES:
                beds.append(y.astype(np.float32))
        except Exception as e:
            logger.warning("  could not read %s: %s", path.name, e)
    return beds


def record_samples(directory: Path, count: int, seconds: float, prompt: str) -> None:
    """Record `count` clips of `seconds` each from the default mic into `directory`."""
    import sounddevice as sd
    import soundfile as sf

    directory.mkdir(parents=True, exist_ok=True)
    existing = len(list(directory.glob("*.wav")))
    logger.info("Recording %d x %.1fs into %s (%d already there)",
                count, seconds, directory, existing)

    for i in range(count):
        input(f"\n  [{i + 1}/{count}] {prompt} — press Enter, then go: ")
        audio = sd.rec(int(seconds * SAMPLE_RATE), samplerate=SAMPLE_RATE,
                       channels=1, dtype="float32")
        sd.wait()
        path = directory / f"{existing + i + 1:03d}.wav"
        sf.write(str(path), audio[:, 0], SAMPLE_RATE)
        logger.info("      saved %s (peak=%.2f)", path.name, float(np.abs(audio).max()))

    logger.info("\nDone. Re-run `python scripts/train_wake_word.py` to train with them.")


# ── Augmentation & clip assembly ─────────────────────────────────────────────

def augment(audio: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Randomly pitch-shift, time-stretch, and re-gain a phrase clip."""
    import librosa

    y = audio
    if rng.random() < 0.8:
        y = librosa.effects.pitch_shift(y, sr=SAMPLE_RATE, n_steps=float(rng.uniform(-3.0, 3.0)))
    if rng.random() < 0.8:
        y = librosa.effects.time_stretch(y, rate=float(rng.uniform(0.9, 1.15)))
    # Wide gain range so the model also learns the phrase spoken from across the
    # room, not just at conversational level right into the mic.
    y = y * float(rng.uniform(0.25, 1.0))
    return y.astype(np.float32)


def background(rng: np.random.Generator, beds: list[np.ndarray]) -> np.ndarray:
    """A 2 s background bed: a random crop of real room audio when available.

    Training against digital silence is what made the first model treat any
    ambient hum as a wake word — a real mic always has a noise floor.
    """
    if beds and rng.random() < 0.75:
        bed = beds[int(rng.integers(0, len(beds)))]
        off = int(rng.integers(0, len(bed) - CLIP_SAMPLES + 1))
        return (bed[off:off + CLIP_SAMPLES] * float(rng.uniform(0.3, 1.3))).astype(np.float32)
    return rng.normal(0.0, float(rng.uniform(0.001, 0.03)), CLIP_SAMPLES).astype(np.float32)


def place_in_clip(
    phrase: np.ndarray, rng: np.random.Generator, beds: list[np.ndarray],
    anywhere: bool = False,
) -> np.ndarray:
    """
    Drop a phrase into a 2 s buffer over a background bed. Positives land near
    the clip end (with a small random trailing gap), mirroring how detection
    fires just after the wake word completes.

    `anywhere` places the phrase at a random offset instead, and is used for
    NEGATIVES. At runtime OWW scores a sliding window and RAW fires if *any*
    frame crosses the threshold, so a negative has to be rejected at every
    alignment — training them end-aligned only left the other 15 window
    positions unlearned, which showed up as streamed negatives scoring far
    higher than the same clips scored one window at a time.
    """
    clip = background(rng, beds)

    if anywhere:
        phrase = phrase[:CLIP_SAMPLES]
        start = int(rng.integers(0, CLIP_SAMPLES - len(phrase) + 1))
    else:
        trail = int(rng.uniform(0.0, 0.3) * SAMPLE_RATE)
        end = CLIP_SAMPLES - trail
        if len(phrase) >= end:
            phrase = phrase[-end:]      # phrase longer than room — keep its tail
            start = 0
        else:
            start = end - len(phrase)
    clip[start:start + len(phrase)] += phrase
    return np.clip(clip, -1.0, 1.0).astype(np.float32)


def noise_clip(rng: np.random.Generator, beds: list[np.ndarray]) -> np.ndarray:
    """A pure non-speech negative: room ambience, silence, white or brown noise."""
    if beds and rng.random() < 0.6:
        return np.clip(background(rng, beds), -1.0, 1.0)
    kind = rng.integers(0, 3)
    if kind == 0:
        return np.zeros(CLIP_SAMPLES, dtype=np.float32)
    if kind == 1:
        return rng.normal(0.0, float(rng.uniform(0.01, 0.08)), CLIP_SAMPLES).astype(np.float32)
    brown = np.cumsum(rng.normal(0.0, 1.0, CLIP_SAMPLES)).astype(np.float32)
    brown /= (np.max(np.abs(brown)) + 1e-9)
    return (brown * float(rng.uniform(0.05, 0.3))).astype(np.float32)


def render_base(
    voices: list[object], phrases: list[str], length_scales: list[float],
    rng: np.random.Generator, label: str,
) -> list[np.ndarray]:
    """Render every (voice, phrase, speed) combination once."""
    base: list[np.ndarray] = []
    for voice in voices:
        for phrase in phrases:
            for ls in length_scales:
                base.append(piper_render(voice, phrase, ls, rng))
    logger.info("  [%s] %d base renders across %d voices", label, len(base), len(voices))
    return base


def assemble(
    base: list[np.ndarray], n_clips: int, rng: np.random.Generator,
    beds: list[np.ndarray], label: str,
    truncate: bool = False, anywhere: bool = False,
) -> list[np.ndarray]:
    """Augment + place base renders into `n_clips` fixed-length clips.

    `truncate` cuts each phrase off partway through, producing the hard negative
    that stops RAW firing on "hey ra…" before the word is finished. `anywhere`
    randomises the alignment (see place_in_clip) — set it for negatives.
    """
    clips: list[np.ndarray] = []
    for i in range(n_clips):
        phrase = augment(base[int(rng.integers(0, len(base)))], rng)
        if truncate:
            phrase = phrase[: max(1, int(len(phrase) * rng.uniform(0.45, 0.8)))]
        clips.append(place_in_clip(phrase, rng, beds, anywhere=anywhere))
        if (i + 1) % 300 == 0:
            logger.info("    [%s] %d / %d", label, i + 1, n_clips)
    return clips


# ── Embeddings (OpenWakeWord feature models) ─────────────────────────────────

def embed(clips: list[np.ndarray]) -> np.ndarray:
    """Featurise 16 kHz clips into OWW embeddings, shape (N, 16, 96)."""
    from openwakeword.utils import AudioFeatures

    af = AudioFeatures(inference_framework="onnx")
    pcm = np.clip(np.stack(clips), -1.0, 1.0)
    pcm16 = (pcm * 32767.0).astype(np.int16)          # OWW requires int16 PCM
    emb = af.embed_clips(pcm16)                        # (N, frames, 96)
    if emb.shape[1] != EMB_FRAMES:                     # keep the last 16 frames
        emb = emb[:, -EMB_FRAMES:, :]
    return emb.astype(np.float32)


# ── Scoring helpers ──────────────────────────────────────────────────────────

def report_and_suggest(pos: np.ndarray, neg: np.ndarray, label: str) -> float:
    """Log the score distributions and return a recommended firing threshold.

    Chosen by sweeping thresholds for best F0.5 — precision-leaning, because a
    wake word that fires at random is worse than one you occasionally repeat.
    Percentile-based picks were tried first and are too easily dragged by the
    handful of hard negatives (near-misses, truncated wake words) that sit high.
    """
    pos, neg = np.asarray(pos, dtype=float), np.asarray(neg, dtype=float)
    best_thr, best_f = 0.5, -1.0
    for thr in np.arange(0.05, 0.96, 0.01):
        tp = float((pos >= thr).sum())
        fp = float((neg >= thr).sum())
        fn = float((pos < thr).sum())
        prec = tp / max(tp + fp, 1e-9)
        rec = tp / max(tp + fn, 1e-9)
        f05 = 1.25 * prec * rec / max(0.25 * prec + rec, 1e-9)
        if f05 >= best_f:  # >= biases toward the stricter (higher) threshold
            best_thr, best_f = float(thr), f05

    logger.info("%s — positives: mean=%.3f p10=%.3f min=%.3f", label,
                pos.mean(), float(np.percentile(pos, 10)), pos.min())
    logger.info("%s — negatives: mean=%.3f p99=%.3f max=%.3f", label,
                neg.mean(), float(np.percentile(neg, 99)), neg.max())
    logger.info("%s — @%.2f: misses %d/%d positives, fires on %d/%d negatives (F0.5=%.3f)",
                label, best_thr, int((pos < best_thr).sum()), len(pos),
                int((neg >= best_thr).sum()), len(neg), best_f)
    return best_thr


# ── Classifier (torch) + ONNX export in OWW's contract ───────────────────────

def train_and_export(X: np.ndarray, y: np.ndarray, output_path: Path) -> None:
    try:
        import torch
        import torch.nn as nn
    except ImportError:
        logger.error("Install: pip install torch")
        sys.exit(1)

    torch.manual_seed(7)
    rng = np.random.default_rng(7)

    # Train / validation split
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]
    n_val = int(len(X) * VAL_FRACTION)
    Xtr, ytr = X[n_val:], y[n_val:]
    Xva, yva = X[:n_val], y[:n_val]
    logger.info("Train: %d (%d pos) | Val: %d (%d pos)",
                len(Xtr), int(ytr.sum()), len(Xva), int(yva.sum()))

    Xtr_t = torch.from_numpy(Xtr)
    ytr_t = torch.from_numpy(ytr).float().unsqueeze(1)
    Xva_t = torch.from_numpy(Xva)
    yva_t = torch.from_numpy(yva).float().unsqueeze(1)

    class WakeClassifier(nn.Module):
        """[B, 16, 96] -> [B, 1] logits."""
        def __init__(self) -> None:
            super().__init__()
            self.body = nn.Sequential(
                nn.Flatten(),
                nn.Linear(EMB_FRAMES * EMB_DIM, 96), nn.ReLU(), nn.Dropout(0.3),
                nn.Linear(96, 32), nn.ReLU(),
                nn.Linear(32, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.body(x)

    model = WakeClassifier()
    # Plain BCE, no pos_weight: 3:1 is a mild imbalance, and upweighting the
    # positives biases the model toward firing — the wrong direction for a wake
    # word. report_and_suggest() picks the operating point on a calibrated model.
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    # Minibatch SGD with early stopping. The previous version took 120 full-batch
    # steps, which is nowhere near convergence — the model came out scoring almost
    # everything high, which is exactly the false-triggering that was observed.
    logger.info("Training classifier (<=%d epochs, batch %d, patience %d)...",
                EPOCHS, BATCH_SIZE, PATIENCE)
    best_loss, best_state, stale = float("inf"), None, 0
    n = len(Xtr_t)
    for epoch in range(EPOCHS):
        model.train()
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, BATCH_SIZE):
            b = perm[s:s + BATCH_SIZE]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[b]), ytr_t[b])
            loss.backward()
            opt.step()
            total += loss.item() * len(b)

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(Xva_t), yva_t))
        if val_loss < best_loss - 1e-4:
            best_loss, stale = val_loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if (epoch + 1) % 25 == 0:
            logger.info("  epoch %3d  train=%.4f  val=%.4f  (best %.4f)",
                        epoch + 1, total / n, val_loss, best_loss)
        if stale >= PATIENCE:
            logger.info("  early stop at epoch %d (val loss stalled)", epoch + 1)
            break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Validation score distribution (embedding-level; the streamed self-check
    # below is the number that actually matters).
    model.eval()
    with torch.no_grad():
        scores = torch.sigmoid(model(Xva_t)).numpy().ravel()
    report_and_suggest(scores[yva == 1], scores[yva == 0], "Validation")

    # Export with a sigmoid head so the ONNX output is a probability in [0, 1],
    # matching OWW's contract: input [batch, 16, 96] -> output [batch, 1].
    class Exported(nn.Module):
        def __init__(self, body: nn.Module) -> None:
            super().__init__()
            self.body = body

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.sigmoid(self.body(x))

    export_model = Exported(model).eval()
    dummy = torch.randn(1, EMB_FRAMES, EMB_DIM)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        export_model, dummy, str(output_path),
        input_names=["x"], output_names=["score"],
        dynamic_axes={"x": {0: "batch"}, "score": {0: "batch"}},
        opset_version=13, dynamo=False,
    )
    logger.info("Model exported to: %s", output_path)


# ── Self-check: load via OpenWakeWord and stream held-out clips ───────────────

def self_check(
    output_path: Path, pos_clips: list[np.ndarray], neg_clips: list[np.ndarray],
) -> float:
    """Stream held-out clips through openwakeword.Model; return the threshold."""
    from openwakeword.model import Model

    oww = Model(wakeword_models=[str(output_path)], inference_framework="onnx")
    name = output_path.stem

    def stream_score(clip: np.ndarray) -> float:
        oww.reset()
        pcm16 = (np.clip(clip, -1.0, 1.0) * 32767.0).astype(np.int16)
        best = 0.0
        for i in range(0, len(pcm16) - 1280 + 1, 1280):
            pred = oww.predict(pcm16[i:i + 1280])
            best = max(best, float(pred.get(name, 0.0)))
        return best

    pos_scores = np.array([stream_score(c) for c in pos_clips])
    neg_scores = np.array([stream_score(c) for c in neg_clips])
    return report_and_suggest(pos_scores, neg_scores, "Held-out (streamed)")


# ── Data assembly ────────────────────────────────────────────────────────────

def build_clips(
    rng: np.random.Generator,
) -> tuple[list[np.ndarray], list[np.ndarray], bool]:
    """Build the shuffled positive and negative clip sets."""
    real_wake = load_real_phrases(WAKE_SAMPLES_DIR)
    beds = load_noise_beds(NOISE_SAMPLES_DIR)
    logger.info("Real data: %d wake recordings, %d noise recordings%s",
                len(real_wake), len(beds),
                "" if real_wake or beds else "  ← run with --record for a big win")

    voices = load_piper_voices()

    logger.info("\nStep 1/4 — Generating clips...")
    wake_base = render_base(voices, WAKE_PHRASES, WAKE_LENGTH_SCALES, rng, "wake")
    neg_base = render_base(
        voices, NEGATIVE_PHRASES + NEAR_MISS_PHRASES, NEG_LENGTH_SCALES, rng, "neg",
    )

    # Real recordings get half the positive budget when present — they are worth
    # far more per clip than synthetic speech, but synthetic keeps speaker variety.
    n_real_pos = N_POSITIVE // 2 if real_wake else 0
    pos = assemble(wake_base, N_POSITIVE - n_real_pos, rng, beds, "wake")
    if n_real_pos:
        pos += assemble(real_wake, n_real_pos, rng, beds, "wake-real")

    n_noise = int(N_NEGATIVE * NOISE_NEG_FRACTION)
    n_partial = int(N_NEGATIVE * PARTIAL_NEG_FRACTION)
    n_speech = N_NEGATIVE - n_noise - n_partial
    neg = assemble(neg_base, n_speech, rng, beds, "neg", anywhere=True)
    neg += assemble(wake_base + real_wake, n_partial, rng, beds, "neg-partial",
                    truncate=True, anywhere=True)
    neg += [noise_clip(rng, beds) for _ in range(n_noise)]
    logger.info("  Positives: %d (%d real-derived) | Negatives: %d "
                "(%d speech + %d truncated-wake + %d noise)",
                len(pos), n_real_pos, len(neg), n_speech, n_partial, n_noise)

    rng.shuffle(pos)  # type: ignore[arg-type]
    rng.shuffle(neg)  # type: ignore[arg-type]
    return pos, neg, bool(real_wake)


def main(argv: list[str] | None = None) -> None:
    # Plain-ASCII description: the module docstring's arrows/ellipses blow up
    # argparse on a cp1252 Windows console.
    parser = argparse.ArgumentParser(
        description="Train the 'Hey RAW' OpenWakeWord model (see the module docstring).",
    )
    parser.add_argument("--record", type=int, metavar="N",
                        help="record N real 'Hey RAW' samples, then exit")
    parser.add_argument("--record-noise", type=float, metavar="SECONDS",
                        help="record SECONDS of room ambience (in 10s takes), then exit")
    args = parser.parse_args(argv)

    if args.record:
        record_samples(WAKE_SAMPLES_DIR, args.record, 2.0,
                       "say 'Hey RAW' (vary distance/tone/speed)")
        return
    if args.record_noise:
        takes = max(1, int(round(args.record_noise / 10.0)))
        record_samples(NOISE_SAMPLES_DIR, takes, 10.0,
                       "stay quiet / make normal room noise (typing, fan, TV)")
        return

    rng = np.random.default_rng(7)

    logger.info("=" * 60)
    logger.info("RAW — 'Hey RAW' Wake Word Model Trainer (OpenWakeWord)")
    logger.info("=" * 60)

    pos, neg, had_real = build_clips(rng)

    # Hold clips back BEFORE embedding so the streamed self-check is honest.
    pos_eval, pos_train = pos[:N_STREAM_EVAL], pos[N_STREAM_EVAL:]
    neg_eval, neg_train = neg[:N_STREAM_EVAL], neg[N_STREAM_EVAL:]

    logger.info("\nStep 2/4 — Extracting OpenWakeWord embeddings...")
    X_pos = embed(pos_train)
    X_neg = embed(neg_train)
    logger.info("  Positive embeddings: %s | Negative embeddings: %s", X_pos.shape, X_neg.shape)

    X = np.concatenate([X_pos, X_neg], axis=0)
    y = np.concatenate([np.ones(len(X_pos)), np.zeros(len(X_neg))]).astype(np.float32)

    logger.info("\nStep 3/4 — Training classifier & exporting ONNX...")
    train_and_export(X, y, OUTPUT_PATH)

    logger.info("\nStep 4/4 — Streaming held-out clips through OpenWakeWord...")
    threshold = self_check(OUTPUT_PATH, pos_eval, neg_eval)

    logger.info("\n Done! Model saved to: %s", OUTPUT_PATH)
    logger.info("\nSet this in raw/config/default.yaml:")
    logger.info("  voice:")
    logger.info("    wake_word:")
    logger.info("      model_path: scripts/hey_raw.onnx")
    logger.info("      sensitivity: %.2f", threshold)
    if not had_real:
        logger.info("\nTrained on synthetic speech only. For a real accuracy jump:")
        logger.info("  python scripts/train_wake_word.py --record 25")
        logger.info("  python scripts/train_wake_word.py --record-noise 60")
        logger.info("  python scripts/train_wake_word.py")


if __name__ == "__main__":
    main()
