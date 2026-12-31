"""Unit tests — Approval Manager."""
import asyncio
from datetime import datetime, timedelta

import pytest

from raw.security.approvals.approval_manager import (
    ApprovalDeniedError,
    ApprovalError,
    ApprovalExpiredError,
    ApprovalManager,
)
from raw.security.permissions.classifier import RiskLevel


@pytest.fixture
def manager() -> ApprovalManager:
    return ApprovalManager(sensitive_ttl=60, critical_ttl=30)


class TestApprovalManager:
    async def test_safe_action_raises(self, manager):
        with pytest.raises(ApprovalError):
            await manager.request_approval("read file", RiskLevel.SAFE)

    async def test_sensitive_approval_granted_on_approve(self, manager):
        aid = await manager.request_approval("modify file", RiskLevel.SENSITIVE)
        result = await manager.process_response(aid, "approve")
        assert result is True

    async def test_sensitive_approval_granted_on_yes(self, manager):
        aid = await manager.request_approval("modify file", RiskLevel.SENSITIVE)
        result = await manager.process_response(aid, "yes")
        assert result is True

    async def test_sensitive_approval_denied_on_no(self, manager):
        aid = await manager.request_approval("modify file", RiskLevel.SENSITIVE)
        result = await manager.process_response(aid, "no")
        assert result is False

    async def test_critical_approval_requires_exact_phrase(self, manager):
        aid = await manager.request_approval("delete files", RiskLevel.CRITICAL)
        result = await manager.process_response(aid, "Confirm critical action")
        assert result is True

    async def test_critical_approval_denied_on_wrong_phrase(self, manager):
        aid = await manager.request_approval("delete files", RiskLevel.CRITICAL)
        result = await manager.process_response(aid, "yes")
        assert result is False

    async def test_expired_sensitive_approval_raises(self, manager):
        manager._sensitive_ttl = 0  # Force immediate expiry
        aid = await manager.request_approval("modify file", RiskLevel.SENSITIVE)
        await asyncio.sleep(0.01)
        with pytest.raises(ApprovalExpiredError):
            await manager.process_response(aid, "approve")

    async def test_unknown_approval_id_raises(self, manager):
        with pytest.raises(ApprovalError):
            await manager.process_response("nonexistent-id", "approve")

    async def test_cleanup_expired_removes_stale(self, manager):
        manager._sensitive_ttl = 0
        await manager.request_approval("modify file", RiskLevel.SENSITIVE)
        await asyncio.sleep(0.01)
        expired = await manager.cleanup_expired()
        assert len(expired) == 1

    def test_approval_prompt_sensitive(self, manager):
        prompt = manager.approval_prompt("modify source code", RiskLevel.SENSITIVE)
        assert "approve" in prompt.lower()

    def test_approval_prompt_critical(self, manager):
        prompt = manager.approval_prompt("delete all files", RiskLevel.CRITICAL)
        assert "Confirm critical action" in prompt


class TestWaitForResolution:
    """Agentic Core: AgentLoop pauses a running tool-use loop by awaiting
    resolution of a specific approval_id from a concurrently-running
    coroutine (SessionManager, once the user's voice/UI response arrives)."""

    async def test_returns_true_when_approved_concurrently(self, manager):
        aid = await manager.request_approval("browser.submit_form", RiskLevel.SENSITIVE)
        waiter = asyncio.create_task(manager.wait_for_resolution(aid))
        await asyncio.sleep(0)  # let the waiter start blocking on the event

        granted = await manager.process_response(aid, "approve")

        assert granted is True
        assert await waiter is True

    async def test_returns_false_when_denied_concurrently(self, manager):
        aid = await manager.request_approval("browser.submit_form", RiskLevel.SENSITIVE)
        waiter = asyncio.create_task(manager.wait_for_resolution(aid))
        await asyncio.sleep(0)

        await manager.process_response(aid, "no")

        assert await waiter is False

    async def test_raises_for_unknown_approval_id(self, manager):
        with pytest.raises(ApprovalError):
            await manager.wait_for_resolution("nonexistent-id")

    async def test_expires_if_never_resolved(self, manager):
        manager._sensitive_ttl = 0
        aid = await manager.request_approval("browser.submit_form", RiskLevel.SENSITIVE)

        with pytest.raises(ApprovalExpiredError):
            await manager.wait_for_resolution(aid)

    async def test_critical_waiter_sees_denial_on_wrong_phrase(self, manager):
        aid = await manager.request_approval("rm -rf staging", RiskLevel.CRITICAL)
        waiter = asyncio.create_task(manager.wait_for_resolution(aid))
        await asyncio.sleep(0)

        await manager.process_response(aid, "yes")  # not the exact critical phrase

        assert await waiter is False
