"""
RAW Security Policy — top-level facade combining all security components.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from raw.config.settings import SecurityConfig, get_config
from raw.security.approvals.approval_manager import ApprovalError, ApprovalManager
from raw.security.permissions.classifier import ActionClassifier, RiskLevel
from raw.security.secret_protection.secret_detector import SecretDetector
from raw.security.validation.workspace_guard import WorkspaceGuard

if TYPE_CHECKING:
    from raw.tools.registry.base_tool import BaseTool


class SecurityPolicy:
    """
    Single entry point for all security decisions in RAW.
    Components use this facade rather than individual engines directly.
    """

    def __init__(self, config: SecurityConfig | None = None) -> None:
        cfg = config or get_config().security

        self.classifier = ActionClassifier(
            extra_critical=cfg.dangerous_commands
        )
        self.approval_manager = ApprovalManager(
            sensitive_ttl=cfg.approvals.sensitive_ttl_seconds,
            critical_ttl=cfg.approvals.critical_ttl_seconds,
            critical_phrase=cfg.approvals.critical_confirmation_phrase,
        )
        self.workspace_guard = WorkspaceGuard(
            allowed_dirs=cfg.workspace.allowed_dirs,
            extra_blocked=cfg.workspace.blocked_dirs,
        )
        self.secret_detector = SecretDetector(
            extra_patterns=[
                (p.name, p.regex) for p in cfg.secret_detection.patterns
            ] if cfg.secret_detection.enabled else [],
            mask_char=cfg.secret_detection.mask_character,
        )

    def classify_action(self, action: str) -> RiskLevel:
        return self.classifier.classify(action)

    async def require_approval(self, action: str) -> str:
        """Request approval for a SENSITIVE or CRITICAL action. Returns approval_id."""
        risk = self.classifier.classify(action)
        if risk == RiskLevel.SAFE:
            raise ApprovalError("SAFE actions do not require approval")
        return await self.approval_manager.request_approval(action, risk)

    async def process_approval_response(self, approval_id: str, response: str) -> bool:
        return await self.approval_manager.process_response(approval_id, response)

    def validate_path(self, path: str) -> str:
        """Validate a filesystem path and return resolved absolute path string."""
        return str(self.workspace_guard.validate(path))

    def sanitize_for_log(self, text: str) -> str:
        """Mask secrets before writing to logs."""
        return self.secret_detector.mask(text)

    def sanitize_for_speech(self, text: str) -> str:
        """Mask secrets before speaking aloud."""
        return self.secret_detector.safe_for_speech(text)

    def add_workspace(self, path: str) -> None:
        self.workspace_guard.add_allowed_dir(path)

    def approval_prompt(self, action: str) -> str:
        risk = self.classifier.classify(action)
        return self.approval_manager.approval_prompt(action, risk)

    # ── Per-tool gating (Agentic Core) ──────────────────────────────────────
    #
    # classify_action() above is a coarse pre-plan check on the raw spoken/typed
    # command text. It cannot see what a tool call will actually do — e.g. "just
    # read the config" sounds SAFE, but if that command resolves to a tool call
    # that deletes a file, the NL classifier would never catch it. The agent
    # loop must gate on the RESOLVED call instead, using the tool's own
    # structured classify_risk(**actual_args). These two methods are that gate.

    def classify_tool_call(self, tool: BaseTool, **kwargs: Any) -> RiskLevel:
        """Classify risk for one resolved tool call, using the tool's own
        structured classify_risk on its real arguments."""
        return tool.classify_risk(**kwargs)

    async def require_tool_approval(self, description: str, risk: RiskLevel) -> str:
        """
        Request approval for a tool call whose risk was already determined via
        classify_tool_call. Unlike require_approval(), this does not re-derive
        risk from NL text — the caller passes the already-known RiskLevel.
        """
        if risk == RiskLevel.SAFE:
            raise ApprovalError("SAFE tool calls do not require approval")
        return await self.approval_manager.request_approval(description, risk)

    def tool_approval_prompt(self, description: str, risk: RiskLevel) -> str:
        """Spoken/displayed prompt for a tool-call approval (risk already known)."""
        return self.approval_manager.approval_prompt(description, risk)

    async def wait_for_tool_approval(self, approval_id: str) -> bool:
        """
        Block until `approval_id` is resolved (granted/denied) by a
        concurrently-running caller, or until it expires on its own. Lets
        AgentLoop pause mid-loop for a voice/UI response without polling.
        """
        return await self.approval_manager.wait_for_resolution(approval_id)
