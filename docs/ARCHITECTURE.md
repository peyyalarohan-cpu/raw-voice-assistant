# RAW — Architecture Document

## Overview

RAW is a voice-controlled AI developer assistant that runs entirely on a developer's laptop. It orchestrates Claude via the Anthropic SDK and Claude Code CLI, with a strict security model, tamper-evident audit logging, and fully local voice I/O.

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                         RAW Core                                │
│                                                                 │
│  ┌─────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │ Voice Engine│    │ Conversation │    │ Security Engine  │  │
│  │             │    │    Engine    │    │                  │  │
│  │ Porcupine   │───▶│ State Machine│───▶│ Classifier       │  │
│  │ Silero VAD  │    │ Context      │    │ Approval Manager │  │
│  │ Faster      │    │ Session Mgr  │    │ Workspace Guard  │  │
│  │  Whisper    │    │              │    │ Secret Detector  │  │
│  │ Piper TTS   │◀───│              │◀───│                  │  │
│  └─────────────┘    └──────┬───────┘    └──────────────────┘  │
│                            │                                    │
│  ┌─────────────┐    ┌──────▼───────┐    ┌──────────────────┐  │
│  │ Audit Engine│    │ Claude       │    │ Memory Engine    │  │
│  │             │    │   Adapter    │    │                  │  │
│  │ Hash-chained│◀───│              │    │ SQLite           │  │
│  │ JSONL log   │    │ SDK (reason) │    │ SQLAlchemy       │  │
│  │             │    │ CLI (execute)│    │ Sessions         │  │
│  └─────────────┘    └──────┬───────┘    │ Preferences      │  │
│                            │            │ Approvals        │  │
│  ┌─────────────────────────▼──────────┐ └──────────────────┘  │
│  │              Tool Framework        │                        │
│  │  FilesystemTool | GitTool |        │                        │
│  │  WorkspaceTool  | Registry         │                        │
│  └────────────────────────────────────┘                        │
└─────────────────────────────────────────────────────────────────┘
```

---

## Data Flow Diagram

```
User speaks "Hey RAW"
        │
        ▼
[Porcupine Wake Word Detector]
        │ WakeWordDetected event
        ▼
[Event Bus] ──────────────────────────────────────┐
        │                                         │
        ▼                                         ▼
[Session Manager]                          [TTS: "How can I help?"]
  state: IDLE → WAKE_DETECTED → LISTENING
        │
        ▼ (user speaks command)
[Silero VAD] — detects speech end
        │
        ▼
[Faster Whisper STT]
        │ text + confidence score
        ▼
[Session Manager]
        │
        ├─ confidence < 0.65 → ask clarification
        │
        ├─ pending approval? → ApprovalManager.process_response()
        │
        └─ new command →
              │
              ▼
          [ActionClassifier]
              │
              ├─ SAFE    → ClaudeAdapter.send()
              ├─ SENSITIVE → request approval → wait → execute
              └─ CRITICAL  → challenge-response → wait → execute
                    │
                    ▼
              [AuditLogger] (hash-chained)
                    │
                    ▼
              [ClaudeAdapter]
              SDK: reasoning
              CLI: file/git execution
                    │
                    ▼
              [Piper TTS] — speaks response sentence-by-sentence
```

---

## State Machine Diagram

```
              ┌──────┐
        ┌────▶│ IDLE │◀─────────────────────────────┐
        │     └──┬───┘                              │
        │        │ wake word detected               │
        │        ▼                                  │
        │  ┌──────────────┐                         │
        │  │ WAKE_DETECTED│──timeout───────────────▶│
        │  └──────┬───────┘                         │
        │         │                                 │
        │         ▼                                 │
        │    ┌─────────┐                            │
        │    │LISTENING│──timeout───────────────────▶│
        │    └────┬────┘                            │
        │         │ speech detected                 │
        │         ▼                                 │
        │   ┌────────────┐                          │
        │   │TRANSCRIBING│──low confidence──────────▶LISTENING
        │   └──────┬─────┘                         │
        │          │                               │
        │          ▼                               │
        │   ┌─────────────┐                        │
        │   │UNDERSTANDING│                         │
        │   └──┬──────┬───┘                         │
        │      │      │                             │
        │   SAFE│   SENSITIVE/CRITICAL              │
        │      │      │                             │
        │      ▼      ▼                             │
        │  ┌──────┐  ┌──────────────────┐           │
        │  │EXEC- │  │WAITING_FOR_      │           │
        │  │UTING │  │RESPONSE          │           │
        │  └──┬───┘  └────────┬─────────┘           │
        │     │               │ user responds        │
        │     │               ▼                      │
        │     │          [approval check]            │
        │     │               │                      │
        │     ▼               ▼                      │
        │  ┌──────────┐  ┌──────────┐               │
        │  │SPEAKING  │  │EXECUTING │               │
        │  └────┬─────┘  └────┬─────┘               │
        │       │             │                      │
        │       ▼             ▼                      │
        │  ┌──────────┐  ┌──────────┐               │
        └──│COMPLETED │  │  ERROR   │───────────────▶│
           └──────────┘  └──────────┘
```

---

## Security Architecture

### Action Classification

Every user command is classified before any execution occurs:

| Level | Examples | Behavior |
|---|---|---|
| SAFE | read file, analyze code, git status | Execute immediately |
| SENSITIVE | write file, git commit, generate code | Require voice approval (60s TTL) |
| CRITICAL | rm -rf, force push, drop database | Challenge-response (30s TTL) |

### Approval Flow

```
User command → Classifier → SENSITIVE/CRITICAL
                                    │
                          ApprovalManager.request_approval()
                                    │
                          RAW speaks the prompt
                                    │
                          User responds (voice)
                                    │
                    ┌──────────────┴──────────────┐
                    │                             │
               TTL expired?                  Response matches?
                    │                             │
                   YES → expire, re-ask          NO → deny
                                                 YES → execute
```

### Workspace Sandboxing

RAW only accesses paths inside `security.workspace.allowed_dirs`. Hardcoded blocks:
- `~/.ssh`, `~/.aws`, `~/.kube`, `~/.gnupg`
- `/etc`, `/System`, `/proc`, `/dev`
- `C:/Windows`, `C:/Program Files`

Any path traversal attempt (containing `..`) is rejected immediately.

### Audit Log Chain

```
Entry 0: previous_hash = "0000...0000" (genesis)
         content = {...}
         entry_hash = sha256(content + genesis)

Entry 1: previous_hash = entry_hash[0]
         content = {...}
         entry_hash = sha256(content + previous_hash)

Entry N: previous_hash = entry_hash[N-1]
         ...
```

Modifying any entry breaks the chain. Verified on startup.

---

## Key Design Decisions

**Async event bus instead of FastAPI** — Components communicate via `asyncio.Queue` pub/sub. No HTTP server, no ports, no request/response overhead.

**Anthropic SDK for reasoning, Claude Code CLI for execution** — The SDK provides a stable, streaming API for conversation. The CLI handles file/git operations with `--output-format json` for reliable parsing.

**Porcupine for wake word** — Has a custom phrase trainer for "Hey RAW". OpenWakeWord has no pre-built "Hey RAW" model and requires training.

**Sentence-level TTS streaming** — Piper renders and plays one sentence at a time. Common phrases are pre-cached as WAV at startup for <300ms response latency.

**SHA-256 hash chain on audit log** — Each log entry chains to the previous. Tampering breaks the chain, detected at startup.
