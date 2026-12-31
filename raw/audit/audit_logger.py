"""
RAW Audit Logger — hash-chained, tamper-evident audit log.

Each entry contains:
  - All audit fields (timestamp, command, tool, risk, etc.)
  - SHA-256 hash of the previous entry (chain)
  - SHA-256 hash of this entry's content (self-hash)

On startup, verify_chain() checks integrity.
Any deletion or modification breaks the chain.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import uuid
from collections import deque
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Optional

import aiofiles

logger = logging.getLogger(__name__)


class AuditResult(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    DENIED = "denied"
    EXPIRED = "expired"


class AuditEntry:
    """A single immutable audit record."""

    def __init__(
        self,
        entry_id: str,
        timestamp: str,
        user_command: str,
        workspace: str,
        tool: str,
        risk_level: str,
        approval_status: str,
        result: AuditResult,
        failure_reason: Optional[str],
        previous_hash: str,
        entry_hash: Optional[str] = None,
        tool_args: Optional[dict[str, Any]] = None,
        session_id: str = "",
    ) -> None:
        self.entry_id = entry_id
        self.timestamp = timestamp
        self.user_command = user_command
        self.workspace = workspace
        self.tool = tool
        self.risk_level = risk_level
        self.approval_status = approval_status
        self.result = result
        self.failure_reason = failure_reason
        self.previous_hash = previous_hash
        # Structured tool-call arguments (already secret-masked by the caller —
        # see SecurityPolicy/AgentLoop — before they ever reach the audit log)
        # and the conversation session that issued the call.
        self.tool_args: dict[str, Any] = tool_args if tool_args is not None else {}
        self.session_id = session_id
        # A brand-new entry (entry_hash=None) computes its own hash from its
        # fields. An entry reconstructed from disk (from_dict) instead passes
        # the hash that was actually stored, so verify_chain can detect if the
        # content was altered after the fact — recomputing here would silently
        # "launder" tampered content into a matching hash.
        self.entry_hash = entry_hash if entry_hash is not None else self._compute_hash()

    def _compute_hash(self) -> str:
        content = json.dumps(
            {
                "entry_id": self.entry_id,
                "timestamp": self.timestamp,
                "user_command": self.user_command,
                "workspace": self.workspace,
                "tool": self.tool,
                "risk_level": self.risk_level,
                "approval_status": self.approval_status,
                "result": self.result,
                "failure_reason": self.failure_reason,
                "previous_hash": self.previous_hash,
                "tool_args": self.tool_args,
                "session_id": self.session_id,
            },
            sort_keys=True,
        )
        return hashlib.sha256(content.encode()).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "entry_id": self.entry_id,
            "timestamp": self.timestamp,
            "user_command": self.user_command,
            "workspace": self.workspace,
            "tool": self.tool,
            "risk_level": self.risk_level,
            "approval_status": self.approval_status,
            "result": self.result,
            "failure_reason": self.failure_reason,
            "previous_hash": self.previous_hash,
            "entry_hash": self.entry_hash,
            "tool_args": self.tool_args,
            "session_id": self.session_id,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "AuditEntry":
        entry = cls(
            entry_id=data["entry_id"],
            timestamp=data["timestamp"],
            user_command=data["user_command"],
            workspace=data["workspace"],
            tool=data["tool"],
            risk_level=data["risk_level"],
            approval_status=data["approval_status"],
            result=AuditResult(data["result"]),
            failure_reason=data.get("failure_reason"),
            previous_hash=data["previous_hash"],
            entry_hash=data["entry_hash"],
            # .get() defaults: log lines written before this schema change
            # won't have these keys. They'll still (correctly) fail hash
            # verification as "changed content" — a schema change to a
            # hash-chained log is a breaking change by design; see
            # SETUP.md for resetting the log in development.
            tool_args=data.get("tool_args"),
            session_id=data.get("session_id", ""),
        )
        return entry


class ChainIntegrityError(Exception):
    """Raised when audit log chain verification fails."""


class AuditLogger:
    """
    Async, append-only, hash-chained audit logger.
    Writes one JSON object per line (JSON Lines format).
    """

    GENESIS_HASH = "0" * 64  # Initial chain anchor

    def __init__(self, log_path: Path) -> None:
        self._log_path = log_path
        self._lock = asyncio.Lock()
        self._last_hash: str = self.GENESIS_HASH
        # Backs recent() so polling it (e.g. from the activity-log UI page)
        # doesn't re-read and re-parse the whole (potentially large/growing)
        # file on every call — only initialize() and log() touch disk.
        self._recent_cache: deque[dict[str, Any]] = deque(maxlen=500)

    async def initialize(self) -> None:
        """Load last known hash + seed the recent-entries cache from the
        existing log (one read), then verify its integrity."""
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        if self._log_path.exists():
            entries = await self._read_all()
            self._verify_entries(entries)
            if entries:
                self._last_hash = entries[-1].entry_hash
            self._recent_cache.extend(e.to_dict() for e in entries)
        else:
            self._last_hash = self.GENESIS_HASH

    async def log(
        self,
        user_command: str,
        workspace: str = "",
        tool: str = "",
        risk_level: str = "SAFE",
        approval_status: str = "not_required",
        result: AuditResult = AuditResult.SUCCESS,
        failure_reason: Optional[str] = None,
        tool_args: Optional[dict[str, Any]] = None,
        session_id: str = "",
    ) -> AuditEntry:
        """
        Append one audit entry.

        `tool_args` must already be secret-masked by the caller (see
        `SecurityPolicy.sanitize_for_log`) — the audit log stores whatever it's
        given verbatim and does not scrub it itself.
        """
        async with self._lock:
            entry = AuditEntry(
                entry_id=str(uuid.uuid4()),
                timestamp=datetime.utcnow().isoformat() + "Z",
                user_command=user_command,
                workspace=workspace,
                tool=tool,
                risk_level=risk_level,
                approval_status=approval_status,
                result=result,
                failure_reason=failure_reason,
                previous_hash=self._last_hash,
                tool_args=tool_args,
                session_id=session_id,
            )
            line = json.dumps(entry.to_dict()) + "\n"
            async with aiofiles.open(self._log_path, "a") as f:
                await f.write(line)
            self._last_hash = entry.entry_hash
            self._recent_cache.append(entry.to_dict())
            return entry

    async def verify_chain(self) -> bool:
        """
        Verify the integrity of the entire audit log chain.
        Raises ChainIntegrityError on tampering.
        """
        entries = await self._read_all()
        return self._verify_entries(entries)

    def _verify_entries(self, entries: list[AuditEntry]) -> bool:
        if not entries:
            return True

        previous_hash = self.GENESIS_HASH
        for i, entry in enumerate(entries):
            if entry.previous_hash != previous_hash:
                raise ChainIntegrityError(
                    f"Chain broken at entry {i} (id={entry.entry_id}): "
                    f"expected previous_hash={previous_hash!r}, "
                    f"got {entry.previous_hash!r}"
                )
            expected_hash = entry._compute_hash()
            if entry.entry_hash != expected_hash:
                raise ChainIntegrityError(
                    f"Entry {i} (id={entry.entry_id}) hash mismatch: "
                    f"stored={entry.entry_hash!r}, computed={expected_hash!r}"
                )
            previous_hash = entry.entry_hash

        return True

    async def _read_all(self) -> list[AuditEntry]:
        if not self._log_path.exists():
            return []
        entries = []
        async with aiofiles.open(self._log_path) as f:
            async for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    logger.warning("Skipping malformed audit log line: %r", line[:200])
                    continue
                entries.append(AuditEntry.from_dict(data))
        return entries

    async def recent(self, n: int = 20) -> list[dict[str, Any]]:
        return list(self._recent_cache)[-n:]
