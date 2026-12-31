# RAW — Security Guide

## Approval Model

RAW uses a three-tier risk classification system. Every action is classified before any execution.

### SAFE
Examples: read file, analyze code, review repository, git status, git diff

- Execute immediately — no approval required
- Still logged in the audit trail
- Still sandboxed to workspace directories

### SENSITIVE
Examples: modify files, generate code, git commit, create branch

- RAW speaks: *"This action will [action]. Do you approve?"*
- User must say: `approve`, `yes`, `confirmed`, `go ahead`, or `do it`
- Approval expires in **60 seconds**
- Expired approval requires re-confirmation

### CRITICAL
Examples: delete files, force push, reset branch, drop database

- RAW speaks: *"This action is classified as critical. Please say: Confirm critical action."*
- User must say exactly: `Confirm critical action`
- Any other response → action denied
- Approval expires in **30 seconds**

---

## Permission Model

### Workspace Sandboxing

RAW only operates on directories explicitly listed in `security.workspace.allowed_dirs`.

```yaml
security:
  workspace:
    allowed_dirs:
      - ~/projects/my-service
      - ~/projects/another-repo
```

Access to unlisted paths is rejected with a security violation.

### Permanently Blocked Paths

Regardless of configuration, RAW always blocks:

| Path | Reason |
|---|---|
| `~/.ssh` | SSH keys |
| `~/.aws` | AWS credentials |
| `~/.kube` | Kubernetes config |
| `~/.gnupg` | GPG keys |
| `/etc` | System configuration |
| `/System` | macOS system |
| `C:/Windows` | Windows system |
| `C:/Program Files` | Windows programs |

### Path Traversal

Any path containing `..` is rejected immediately before resolution.

---

## Threat Model

| Threat | Mitigation |
|---|---|
| Accidental destructive command | Critical action classification + challenge-response |
| Credential exposure in voice response | Secret detector masks all known secret patterns |
| File access outside project | Workspace allowlist + blocked directory list |
| Audit log tampering | SHA-256 hash chain — verified on startup |
| Eavesdropping on TTS output | Secrets masked before speech synthesis |
| Path traversal attacks | `..` blocked; resolved paths checked against allowlist |
| Dangerous CLI commands | Pattern matching classifies as CRITICAL before execution |
| Approval replay attacks | Each approval has a UUID, consumed on first use |
| Approval timing attacks | Hard TTL: 60s (sensitive), 30s (critical) |

---

## Audit Strategy

### What is logged

Every RAW action produces an audit entry containing:

```json
{
  "entry_id": "uuid",
  "timestamp": "2026-01-01T12:00:00Z",
  "user_command": "review the service implementation",
  "workspace": "/projects/my-service",
  "tool": "claude_adapter",
  "risk_level": "SAFE",
  "approval_status": "not_required",
  "result": "success",
  "failure_reason": null,
  "previous_hash": "abc123...",
  "entry_hash": "def456..."
}
```

Secrets are masked in `user_command` before logging.

### Tamper detection

The audit log uses a SHA-256 hash chain. On startup, RAW verifies:

1. Each entry's `previous_hash` matches the previous entry's `entry_hash`
2. Each entry's stored `entry_hash` matches the recomputed hash of its content

If either check fails, RAW raises `ChainIntegrityError` and logs a warning.

### Log location

```
raw/logs/audit.jsonl
```

One JSON object per line (JSON Lines format). Append-only — never overwritten.

---

## Secret Detection Patterns

RAW scans all outgoing text (spoken responses and log entries) for:

| Pattern | Description |
|---|---|
| `AKIA[0-9A-Z]{16}` | AWS Access Key |
| AWS secret key pattern | AWS Secret Access Key |
| `api_key=...` | Generic API keys |
| `password=...` | Passwords |
| `token=...` | Tokens |
| `-----BEGIN * PRIVATE KEY-----` | Private certificates |
| `gh[pousr]_...` | GitHub tokens |
| JWT pattern | JSON Web Tokens |

Matched text is replaced with `█` characters before speaking or logging.

To add custom patterns, extend `security.secret_detection.patterns` in `default.yaml`.
