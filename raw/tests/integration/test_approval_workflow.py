"""Integration tests — Full approval workflow."""
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from raw.security.approvals.approval_manager import ApprovalManager, ApprovalExpiredError
from raw.security.permissions.classifier import ActionClassifier, RiskLevel


class TestFullApprovalWorkflow:
    """Simulate a complete SENSITIVE action approval flow."""

    async def test_sensitive_approval_full_flow(self):
        manager = ApprovalManager()
        classifier = ActionClassifier()

        command = "implement the three improvements in the service"
        risk = classifier.classify(command)
        assert risk == RiskLevel.SENSITIVE

        # Request approval
        approval_id = await manager.request_approval(command, risk)
        pending = await manager.get_pending(approval_id)
        assert pending is not None
        assert pending.is_pending

        # User says "approve"
        result = await manager.process_response(approval_id, "approve")
        assert result is True

        # Approval should be consumed
        after = await manager.get_pending(approval_id)
        assert after is None

    async def test_critical_approval_full_flow(self):
        manager = ApprovalManager()
        classifier = ActionClassifier()

        command = "rm -rf dist"
        risk = classifier.classify(command)
        assert risk == RiskLevel.CRITICAL

        approval_id = await manager.request_approval(command, risk)

        # Wrong response — denied
        result = await manager.process_response(approval_id, "yes please")
        assert result is False

        # New approval needed for retry
        approval_id2 = await manager.request_approval(command, risk)
        result2 = await manager.process_response(approval_id2, "Confirm critical action")
        assert result2 is True

    async def test_expired_approval_requires_reconfirmation(self):
        manager = ApprovalManager(sensitive_ttl=0)  # Immediate expiry

        approval_id = await manager.request_approval("modify file", RiskLevel.SENSITIVE)

        import asyncio
        await asyncio.sleep(0.01)  # Let it expire

        with pytest.raises(ApprovalExpiredError):
            await manager.process_response(approval_id, "approve")

    async def test_multiple_concurrent_approvals(self):
        manager = ApprovalManager()

        id1 = await manager.request_approval("write file A", RiskLevel.SENSITIVE)
        id2 = await manager.request_approval("write file B", RiskLevel.SENSITIVE)

        r1 = await manager.process_response(id1, "approve")
        r2 = await manager.process_response(id2, "no")

        assert r1 is True
        assert r2 is False
