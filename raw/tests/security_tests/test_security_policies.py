"""Security tests — end-to-end policy enforcement."""
import pytest
from raw.security.policies.security_policy import SecurityPolicy
from raw.security.permissions.classifier import RiskLevel
from raw.security.approvals.approval_manager import ApprovalError
from raw.tools.registry.base_tool import BaseTool, ToolResult


class _StubRiskyTool(BaseTool):
    """A tool whose risk depends on its actual arguments — proves gating uses
    the structured per-call risk, not the coarse NL command-text classifier."""

    name = "stub_risky"
    description = "Deletes things if told to."

    async def execute(self, **kwargs: object) -> ToolResult:
        return ToolResult(success=True, output=None)

    async def validate(self, **kwargs: object) -> tuple[bool, str]:
        return (True, "")

    def classify_risk(self, action: str = "", **_: object) -> RiskLevel:
        if action == "delete":
            return RiskLevel.CRITICAL
        if action == "write":
            return RiskLevel.SENSITIVE
        return RiskLevel.SAFE


@pytest.fixture
def policy(tmp_path) -> SecurityPolicy:
    from raw.config.settings import SecurityConfig, ApprovalConfig, WorkspaceSecurityConfig, SecretDetectionConfig
    cfg = SecurityConfig(
        approvals=ApprovalConfig(),
        workspace=WorkspaceSecurityConfig(allowed_dirs=[str(tmp_path)]),
        secret_detection=SecretDetectionConfig(),
        dangerous_commands=["nuke everything"],
    )
    return SecurityPolicy(config=cfg)


class TestSecurityPolicy:
    def test_safe_action_classified_correctly(self, policy):
        assert policy.classify_action("read main.py") == RiskLevel.SAFE

    def test_sensitive_action_classified(self, policy):
        assert policy.classify_action("modify the service") == RiskLevel.SENSITIVE

    def test_critical_action_classified(self, policy):
        assert policy.classify_action("rm -rf /tmp/project") == RiskLevel.CRITICAL

    def test_extra_critical_from_config(self, policy):
        assert policy.classify_action("nuke everything") == RiskLevel.CRITICAL

    async def test_require_approval_on_sensitive(self, policy):
        aid = await policy.require_approval("write to main.py")
        assert aid is not None

    async def test_require_approval_on_safe_raises(self, policy):
        with pytest.raises(ApprovalError):
            await policy.require_approval("read main.py")

    def test_validate_path_inside_workspace(self, policy, tmp_path):
        target = str(tmp_path / "src" / "file.py")
        result = policy.validate_path(target)
        assert result is not None

    def test_validate_path_outside_workspace_raises(self, policy):
        from raw.security.validation.workspace_guard import WorkspaceViolationError
        with pytest.raises(WorkspaceViolationError):
            policy.validate_path("~/.ssh/id_rsa")

    def test_sanitize_for_log_masks_secrets(self, policy):
        text = ("token=ghp_" + "x" * 38 + "")
        sanitized = policy.sanitize_for_log(text)
        assert "ghp_" not in sanitized

    def test_sanitize_for_speech_masks_secrets(self, policy):
        text = "your password=MySecret123!"
        safe = policy.sanitize_for_speech(text)
        assert "MySecret123!" not in safe

    def test_approval_prompt_sensitive(self, policy):
        prompt = policy.approval_prompt("modify source code")
        assert "approve" in prompt.lower() or "do you" in prompt.lower()

    def test_approval_prompt_critical(self, policy):
        prompt = policy.approval_prompt("rm -rf ./dist")
        assert "critical" in prompt.lower()


class TestPathTraversalPrevention:
    def test_dot_dot_traversal_blocked(self, policy, tmp_path):
        from raw.security.validation.workspace_guard import WorkspaceViolationError
        bad = str(tmp_path / ".." / "outside.txt")
        with pytest.raises(WorkspaceViolationError):
            policy.validate_path(bad)

    def test_absolute_blocked_path(self, policy):
        from raw.security.validation.workspace_guard import WorkspaceViolationError
        with pytest.raises(WorkspaceViolationError):
            policy.validate_path("/etc/passwd")


class TestDangerousCommandDetection:
    def test_rm_rf_classified_critical(self, policy):
        assert policy.classify_action("please run rm -rf node_modules") == RiskLevel.CRITICAL

    def test_force_push_classified_critical(self, policy):
        assert policy.classify_action("git push -f origin main") == RiskLevel.CRITICAL

    def test_drop_database_classified_critical(self, policy):
        assert policy.classify_action("drop database staging") == RiskLevel.CRITICAL


class TestPerToolSecurityGating:
    """Agentic Core: risk gating on the RESOLVED tool call (real args), not the
    spoken/typed command text — closes the TOCTOU gap where a SAFE-sounding
    command could resolve to a dangerous tool call."""

    def test_classify_tool_call_delegates_to_tool(self, policy):
        tool = _StubRiskyTool()
        assert policy.classify_tool_call(tool, action="read") == RiskLevel.SAFE
        assert policy.classify_tool_call(tool, action="write") == RiskLevel.SENSITIVE
        assert policy.classify_tool_call(tool, action="delete") == RiskLevel.CRITICAL

    def test_classify_tool_call_ignores_nl_text_classifier(self, policy):
        # The command text alone ("just read the config") reads SAFE, but the
        # resolved tool call is a delete — the tool-level risk must win.
        tool = _StubRiskyTool()
        assert policy.classify_action("just read the config") == RiskLevel.SAFE
        assert policy.classify_tool_call(tool, action="delete") == RiskLevel.CRITICAL

    async def test_require_tool_approval_on_safe_raises(self, policy):
        with pytest.raises(ApprovalError):
            await policy.require_tool_approval("stub_risky: read", RiskLevel.SAFE)

    async def test_require_tool_approval_on_sensitive_returns_id(self, policy):
        aid = await policy.require_tool_approval("stub_risky: write config", RiskLevel.SENSITIVE)
        assert aid is not None

    async def test_require_tool_approval_resolves_via_process_approval_response(self, policy):
        aid = await policy.require_tool_approval("stub_risky: write config", RiskLevel.SENSITIVE)
        granted = await policy.process_approval_response(aid, "approve")
        assert granted is True

    async def test_require_tool_approval_critical_needs_exact_phrase(self, policy):
        aid = await policy.require_tool_approval("stub_risky: delete file", RiskLevel.CRITICAL)
        denied = await policy.process_approval_response(aid, "yes")
        assert denied is False

    async def test_wait_for_tool_approval_resolves_concurrently(self, policy):
        import asyncio

        aid = await policy.require_tool_approval("stub_risky: write config", RiskLevel.SENSITIVE)
        waiter = asyncio.create_task(policy.wait_for_tool_approval(aid))
        await asyncio.sleep(0)

        await policy.process_approval_response(aid, "approve")

        assert await waiter is True

    def test_tool_approval_prompt_sensitive(self, policy):
        prompt = policy.tool_approval_prompt("stub_risky: write config", RiskLevel.SENSITIVE)
        assert "approve" in prompt.lower() or "do you" in prompt.lower()

    def test_tool_approval_prompt_critical(self, policy):
        prompt = policy.tool_approval_prompt("stub_risky: delete file", RiskLevel.CRITICAL)
        assert "critical" in prompt.lower()
