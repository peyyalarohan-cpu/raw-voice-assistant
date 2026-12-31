"""
RAW Approval Manager.
Tracks pending approvals, enforces TTLs, and validates critical confirmations.
"""
from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional

from raw.security.permissions.classifier import RiskLevel


@dataclass
class PendingApproval:
    approval_id: str
    action: str
    risk_level: RiskLevel
    requested_at: datetime
    ttl_seconds: int
    granted: bool = False
    denied: bool = False
    # Set by process_response when this approval is resolved (granted, denied,
    # or found expired) — lets a concurrently-running caller (AgentLoop, via
    # wait_for_resolution) block until a voice/UI response arrives instead of
    # polling.
    resolved_event: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def expires_at(self) -> datetime:
        return self.requested_at + timedelta(seconds=self.ttl_seconds)

    @property
    def is_expired(self) -> bool:
        return datetime.utcnow() > self.expires_at

    @property
    def is_pending(self) -> bool:
        return not self.granted and not self.denied and not self.is_expired


class ApprovalError(Exception):
    pass


class ApprovalDeniedError(ApprovalError):
    pass


class ApprovalExpiredError(ApprovalError):
    pass


class ApprovalManager:
    """
    Manages approval lifecycle for SENSITIVE and CRITICAL actions.

    - SENSITIVE: requires "approve" / "yes" / "confirmed"
    - CRITICAL: requires exact phrase "Confirm critical action"
    TTLs enforced strictly.
    """

    SENSITIVE_TTL = 60
    CRITICAL_TTL = 30
    CRITICAL_PHRASE = "Confirm critical action"

    def __init__(
        self,
        sensitive_ttl: int = 60,
        critical_ttl: int = 30,
        critical_phrase: str = "Confirm critical action",
    ) -> None:
        self._sensitive_ttl = sensitive_ttl
        self._critical_ttl = critical_ttl
        self._critical_phrase = critical_phrase
        self._pending: dict[str, PendingApproval] = {}
        self._lock = asyncio.Lock()

    async def request_approval(self, action: str, risk_level: RiskLevel) -> str:
        """Create a pending approval and return its ID."""
        if risk_level == RiskLevel.SAFE:
            raise ApprovalError("SAFE actions do not require approval")

        ttl = self._sensitive_ttl if risk_level == RiskLevel.SENSITIVE else self._critical_ttl
        approval = PendingApproval(
            approval_id=str(uuid.uuid4()),
            action=action,
            risk_level=risk_level,
            requested_at=datetime.utcnow(),
            ttl_seconds=ttl,
        )
        async with self._lock:
            self._pending[approval.approval_id] = approval
        return approval.approval_id

    async def process_response(self, approval_id: str, user_response: str) -> bool:
        """
        Evaluate user response against the pending approval.
        Returns True if granted, raises on failure.
        """
        async with self._lock:
            approval = self._pending.get(approval_id)
            if approval is None:
                raise ApprovalError(f"No pending approval with id {approval_id}")

            if approval.is_expired:
                approval.resolved_event.set()
                del self._pending[approval_id]
                raise ApprovalExpiredError(
                    f"Approval for '{approval.action}' expired after {approval.ttl_seconds}s"
                )

            response = user_response.strip()

            if approval.risk_level == RiskLevel.CRITICAL:
                granted = response.lower() == self._critical_phrase.lower()
            else:
                granted = response.lower() in {"approve", "yes", "confirmed", "go ahead", "do it"}

            if granted:
                approval.granted = True
            else:
                approval.denied = True

            approval.resolved_event.set()
            del self._pending[approval_id]
            return granted

    async def wait_for_resolution(self, approval_id: str) -> bool:
        """
        Block until the pending approval with this ID is resolved (granted or
        denied) via process_response, or until its TTL elapses on its own.

        Must be called while the approval is still pending — the intended
        calling convention is to call this immediately after
        request_approval() returns the id, before any other coroutine has a
        chance to resolve (and thus remove) it.
        """
        async with self._lock:
            approval = self._pending.get(approval_id)
        if approval is None:
            raise ApprovalError(f"No pending approval with id {approval_id}")

        remaining = (approval.expires_at - datetime.utcnow()).total_seconds()
        if remaining <= 0:
            raise ApprovalExpiredError(
                f"Approval for '{approval.action}' expired after {approval.ttl_seconds}s"
            )

        try:
            await asyncio.wait_for(approval.resolved_event.wait(), timeout=remaining)
        except TimeoutError:
            raise ApprovalExpiredError(
                f"Approval for '{approval.action}' timed out waiting for a response"
            ) from None

        return approval.granted

    async def get_pending(self, approval_id: str) -> Optional[PendingApproval]:
        async with self._lock:
            return self._pending.get(approval_id)

    async def cleanup_expired(self) -> list[str]:
        """Remove and return IDs of expired approvals."""
        async with self._lock:
            expired = [aid for aid, a in self._pending.items() if a.is_expired]
            for aid in expired:
                del self._pending[aid]
            return expired

    def approval_prompt(self, action: str, risk_level: RiskLevel) -> str:
        """Return the spoken prompt RAW should say to the user."""
        if risk_level == RiskLevel.SENSITIVE:
            return f"This action will {action}. Do you approve?"
        else:
            return (
                f"This action is classified as critical. "
                f"Please say: {self._critical_phrase}."
            )
