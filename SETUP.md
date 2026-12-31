# RAW — Setup Guide

## Prerequisites

| Requirement | Version |
|---|---|
| Python | 3.12+ |
| Node.js | 18+ (for Claude Code CLI) |
| Microphone | Any system microphone |
| Speaker | Any audio output |

---

## 1. Clone / open the project

```bash
cd ~/Desktop/RAW
```

## 2. Create a virtual environment

```bash
python3.12 -m venv .venv
source .venv/bin/activate        # macOS / Linux
.venv\Scripts\activate           # Windows
```

## 3. Install dependencies

```bash
pip install -e ".[dev]"
```

## 4. Install the browser for the web-research plugin

The Agentic Core's browser tool (navigate/search/read a page) runs on
Playwright. The Python package installs with the other dependencies in step 3
(it's declared in `pyproject.toml`), but the actual browser binary is a
separate one-time download:

```bash
playwright install chromium
```

Runs headless and isolated — no persisted cookies/profile, so the agent
never touches your real logins or sessions.

## 5. Install Claude Code CLI

```bash
npm install -g @anthropic-ai/claude-code
claude --version   # verify
```

## 6. Authenticate with Claude

RAW reaches Claude in two places: the Anthropic SDK (reasoning) and the Claude Code
CLI (file/git execution). Pick **one** of the options below — a single sign-in covers
both. Either way, no other API keys are required; all voice components are free and local.

```bash
cp .env.example .env    # then set RAW_ENV / RAW_LOG_LEVEL as desired
```

### Option A — Claude subscription / OAuth login (recommended, no API key)

Sign in once and leave `ANTHROPIC_API_KEY` **blank** in `.env`. The stored OAuth
profile is read by both the Anthropic SDK and the `claude` CLI, so this covers RAW's
reasoning and execution paths together:

```bash
ant auth login        # opens a browser; stores an OAuth profile the SDK reads
# — or, to sign the Claude Code CLI into your Pro/Max subscription —
claude                # then follow the /login prompt
```

Use one login method. If you run both `ant auth login` and Claude Code's `/login`,
they may warn about a credential conflict — keep one.

If `ant` isn't installed and `claude` is already logged in (`claude auth status`),
`claude setup-token` mints a long-lived OAuth token tied to your subscription —
but it's a **Bearer token** (`sk-ant-oat01-...`), not an API key, so it goes in
`ANTHROPIC_AUTH_TOKEN`, not `ANTHROPIC_API_KEY`:

```
ANTHROPIC_AUTH_TOKEN=sk-ant-oat01-...
```

### Option B — API key

Set the key in `.env`:

```
ANTHROPIC_API_KEY=sk-ant-...
```

RAW passes it to the SDK explicitly and exports it for the `claude` CLI.

> If neither is configured, RAW fails on the first request with a message telling you
> to set a key or sign in.

## 7. Download Piper TTS voice model

```bash
pip install piper-tts
# Model auto-downloads on first run, or manually:
python -c "from piper.voice import PiperVoice; PiperVoice.load('en_US-lessac-medium')"
```

## 8. Configure your workspace

Edit `raw/config/default.yaml` — add your project paths:

```yaml
security:
  workspace:
    allowed_dirs:
      - ~/projects/my-service
      - ~/projects/another-repo
```

Or pass at runtime:

```bash
raw --workspace ~/projects/my-service
```

## 9. Train the "Hey RAW" wake word model (recommended)

RAW ships with a built-in fallback wake word while you train your own.
Training is fully automated — no microphone recordings needed, just run:

```bash
pip install skl2onnx  # one-time extra dep for training
python scripts/train_wake_word.py
```

Takes ~5-10 minutes on CPU. Generates `scripts/hey_raw.onnx`.

Then enable it in `raw/config/default.yaml`:

```yaml
voice:
  wake_word:
    model_path: scripts/hey_raw.onnx
```

Until then, RAW uses a built-in OpenWakeWord model as placeholder.

---

## Running RAW

```bash
# With workspace path
raw --workspace ~/projects/my-service

# Without workspace (read-only operations only)
raw
```

## Running tests

```bash
pytest                          # All tests with coverage
pytest raw/tests/unit/          # Unit tests only
pytest raw/tests/security_tests # Security tests only
pytest -v -k "classifier"       # Specific test
```

## Troubleshooting

**"No custom 'Hey RAW' model found. Using built-in fallback"**
→ Run `python scripts/train_wake_word.py` to generate your own model.

**"Claude Code CLI not found"**
→ Run `npm install -g @anthropic-ai/claude-code` and ensure `claude` is on your PATH.

**Audio not detected**
→ Check microphone permissions in System Settings. Run `python -c "import pyaudio; p = pyaudio.PyAudio(); print(p.get_default_input_device_info())"` to verify.

**"Chain integrity error" on startup**
→ Audit log may have been corrupted. Back up `raw/logs/audit.jsonl` and delete it to start fresh.

**Piper model download fails**
→ Manually download from [rhasspy/piper-voices](https://github.com/rhasspy/piper/releases) and set the path in config.

**"BrowserSession.initialize() must be called before use" / browser tool fails to launch**
→ Run `playwright install chromium` (see step 4) — the Python package alone doesn't include the browser binary.
