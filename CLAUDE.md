# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What RAW is

RAW is a **voice-controlled AI developer assistant** that runs entirely on a developer's laptop. You say "Hey RAW", speak a command, and it orchestrates Claude to reason about and execute coding/git tasks — gated by a three-tier security model and tamper-evident audit logging. All voice I/O (wake word, VAD, STT, TTS) is local and free; only Claude access needs credentials — either an `ANTHROPIC_API_KEY` or a Claude subscription / OAuth login.

## Commands

```bash
# Setup (editable install with dev deps)
pip install -e ".[dev]"
npm install -g @anthropic-ai/claude-code   # RAW shells out to the `claude` CLI

# Run
raw --workspace ~/projects/my-service   # console script → raw.app.main:main; UI at http://localhost:7333
raw                                     # no workspace = read-only (no allowed_dirs)

# Tests (pytest config in pyproject.toml)
pytest                                  # ALL tests + coverage; FAILS if coverage < 80% (--cov-fail-under=80)
pytest raw/tests/unit/                  # unit only
pytest raw/tests/security_tests/        # security only
pytest -v -k "classifier"               # single test by keyword
pytest raw/tests/unit/test_security/test_classifier.py   # single file

# Lint / typecheck
ruff check raw/                         # line-length 100, rules E/F/I/UP/B/SIM
mypy raw/                               # strict mode

# Train the "Hey RAW" wake word model (~10 min CPU, one-time) → scripts/hey_raw.onnx
python scripts/train_wake_word.py --record 25        # optional: real samples of your voice
python scripts/train_wake_word.py --record-noise 60  # optional: your room's noise floor
python scripts/train_wake_word.py                    # trains; prints the sensitivity to use
```

Note: `pytest` always runs with `--cov-fail-under=80`, so a green run requires ≥80% coverage — adding untested code can turn the suite red even when every test passes.

## Architecture

RAW is a single async process. There is **no HTTP framework** — components talk over an in-process async event bus. `raw/app/main.py` is the composition root: it constructs every engine, wires them via the event bus and direct callbacks, and drives the lifecycle. Read it first to understand how the pieces connect.

### The event-driven core
- **EventBus** (`raw/core/lifecycle/event_bus.py`) — typed pub/sub over a single `asyncio.Queue`. All cross-component signalling uses `EventType` enum events. Handler exceptions are caught and logged, never propagated.
- **LifecycleManager** (`raw/core/lifecycle/lifecycle.py`) — ordered startup/shutdown hooks + signal handling. Engines register `on_startup`/`on_shutdown` in `main.py`.
- **Container** (`raw/core/dependency_injection/container.py`) — lightweight name-keyed lazy-singleton DI. Note: `main.py` mostly wires by hand; the container's `override()` exists primarily for tests.

### Conversation flow (the heart of the app)
`SessionManager` (`raw/conversation/session_manager/session_manager.py`) orchestrates one voice session end-to-end. The canonical path:

```
wake word → handle_wake() → "How can I help?"
transcription → handle_transcription(text, confidence)
   confidence < 0.65 → ask to repeat
   pending approval?  → _handle_approval_response()
   else               → _process_command()
                          classify_action() → SAFE   → _execute_command()  (calls Claude, speaks result)
                                              SENSITIVE/CRITICAL → require_approval() → wait for voice reply
```

- **StateMachine** (`raw/conversation/state_machine/states.py`) enforces `VALID_TRANSITIONS`; an illegal transition raises `InvalidTransitionError`. When adding a new state or flow, update `VALID_TRANSITIONS` or transitions will throw at runtime.
- Pending approvals and clarifications are tracked on `ConversationContext`, not the state machine — a transcription is interpreted differently depending on `pending_approval` / `pending_clarification`.

### Two-layer Claude integration
`ClaudeAdapter` (`raw/agents/claude_adapter/claude_adapter.py`) deliberately splits responsibility:
- **Anthropic SDK** (`send()`) — streaming reasoning/conversation. Heuristically detects when Claude is asking the user a question (`_is_question` / `_QUESTION_PATTERNS`) and surfaces it as `needs_clarification` so the session asks the user back.
- **Claude Code CLI** (`send_to_claude_code()`) — actual file/git execution via `claude --print --output-format json` subprocess in the workspace dir. The user never touches the CLI directly.

### Security pipeline — everything routes through `SecurityPolicy`
`SecurityPolicy` (`raw/security/policies/security_policy.py`) is the single facade; other code should use it rather than the sub-engines directly. It composes:
- **ActionClassifier** (`permissions/classifier.py`) — regex/keyword classification of the natural-language command into `SAFE | SENSITIVE | CRITICAL`. **Critical patterns take precedence**, then sensitive, default SAFE. `dangerous_commands` from config are added as extra critical patterns. Classification is on the *spoken command text*, not on resolved tool calls.
- **ApprovalManager** (`approvals/`) — SENSITIVE needs a voice "approve"/"yes"/etc within 60s; CRITICAL needs the exact phrase "Confirm critical action" within 30s. Each approval has a UUID consumed on first use.
- **WorkspaceGuard** (`validation/workspace_guard.py`) — filesystem access is allowlisted to `security.workspace.allowed_dirs`; a hardcoded blocklist (`~/.ssh`, `~/.aws`, `/etc`, `C:/Windows`, …) always wins, and any path containing `..` is rejected before resolution.
- **SecretDetector** (`secret_protection/`) — masks secret patterns with `█` before text is **spoken or logged**. `sanitize_for_speech()` and `sanitize_for_log()` are called on all outgoing text.

### Audit log — hash-chained and verified on startup
`AuditLogger` (`raw/audit/audit_logger.py`) appends one JSON object per line to `raw/logs/audit.jsonl`. Each entry's `entry_hash = sha256(content + previous_hash)`, forming a chain from a genesis hash of 64 zeros. `verify_chain()` runs at startup; any edit/deletion raises `ChainIntegrityError`. If you need to reset the log during development, delete the file (see SETUP.md troubleshooting) — you cannot hand-edit it.

### Tool framework
Tools (`raw/tools/`) inherit `BaseTool` (`registry/base_tool.py`) implementing `execute` / `validate` / `classify_risk` (+ optional `rollback`) and are registered in a `ToolRegistry`. Existing tools: `FilesystemTool`, `GitTool`, `WorkspaceTool` — each is constructed with the `WorkspaceGuard` so all paths go through sandbox validation. New tools drop into the registry without touching `main.py`'s core wiring beyond registration.

### Voice engines (`raw/voice/`)
`WakeWordDetector` (OpenWakeWord) → `SileroVAD` → `FasterWhisperSTT` → `PiperTTS`. TTS speaks sentence-by-sentence and pre-caches common phrases at startup for low latency. VAD interruption stops TTS mid-speech (`vad.on_interrupted(tts.stop)`).

### Config & memory
- **Config** (`raw/config/settings.py`, `default.yaml`) — Pydantic models loaded from `default.yaml`, then a few env overrides from `.env` (`RAW_ENV`, `RAW_LOG_LEVEL`). Accessed via the `get_config()` singleton. To change classification keywords, secret patterns, TTLs, or the voice/model settings, edit `default.yaml`.
- **Memory** (`raw/memory/`) — SQLite via async SQLAlchemy (`persistence/`), fronted by `MemoryManager` for conversation history, recent commands, and approval records.

### UI server
`UIServer` (`raw/ui/server.py`) is an aiohttp HTTP + WebSocket server on port 7333, started/stopped as a lifecycle hook. It serves the static frontend (`raw/ui/static/index.html`) and subscribes to event-bus events (`STATE_CHANGED`, `TRANSCRIPTION_COMPLETE`, `APPROVAL_NEEDED`, etc.), forwarding each as a typed JSON message to every connected browser. The WebSocket is currently one-way (server → client); it doesn't consume incoming client messages. `main.py` also monkey-patches `wake_detector._predict_with_score` to pipe live wake-word scores to the UI.

## Conventions & gotchas
- Python **3.12+**, `from __future__ import annotations` everywhere, fully async (`asyncio_mode = "auto"` — no need to mark async tests). mypy runs in **strict** mode; keep types complete.
- Prefer the `SecurityPolicy` facade over reaching into individual security engines.
- Any user-facing text that could contain secrets must pass through `sanitize_for_speech` / `sanitize_for_log`.
- This directory is **not a git repository**, so `GitTool` operates on the user's `--workspace`, not on RAW itself.
- **Doc drift:** `docs/ARCHITECTURE.md` mentions "Porcupine" for wake word, but the actual implementation and config use **OpenWakeWord** (`pyproject.toml`, `default.yaml`, `WakeWordDetector`). Trust the code.
- **Auth:** `ClaudeAdapter._build_client` passes `ANTHROPIC_API_KEY` (read from RAW's settings, not just the raw env) to the SDK when set, and otherwise builds a bare client so the SDK resolves a Claude subscription / OAuth login (`claude` or `ant auth login`) or on-disk profile. The same key is injected into the `claude` CLI subprocess env. Missing credentials surface as a clear `RuntimeError` (`_NO_CREDENTIALS_HELP`) on the first request, not at startup. See SETUP.md §5.
- **Security note:** a real-looking `sk-ant-...` key was previously committed in `.env`/`.env.example`; it has been removed but should be **rotated** in case it was ever live.
