"""
RAW Git Tool — status, diff, commit, branch creation within workspace.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.workspace_guard import WorkspaceGuard
from raw.tools.registry.base_tool import BaseTool, ToolResult

ALLOWED_OPERATIONS = {"status", "diff", "commit", "branch", "log"}


class GitTool(BaseTool):
    name = "git"
    description = "Git operations: status, diff, commit, branch creation"
    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": sorted(ALLOWED_OPERATIONS),
                "description": "Which git operation to run.",
            },
            "repo_path": {"type": "string", "description": "Path to the git repository."},
            "message": {"type": "string", "description": "Commit message (operation=commit)."},
            "branch_name": {
                "type": "string", "description": "New branch name (operation=branch)."
            },
            "file_path": {
                "type": "string", "description": "Restrict diff to this file (optional)."
            },
            "n": {"type": "integer", "description": "Max entries to return (operation=log)."},
        },
        "required": ["operation", "repo_path"],
    }

    def __init__(self, workspace_guard: WorkspaceGuard) -> None:
        self._guard = workspace_guard

    async def validate(self, operation: str, repo_path: str, **kwargs: Any) -> tuple[bool, str]:
        if operation not in ALLOWED_OPERATIONS:
            return False, (
                f"Operation '{operation}' not allowed. "
                f"Allowed: {', '.join(sorted(ALLOWED_OPERATIONS))}"
            )
        try:
            self._guard.validate(repo_path)
        except PermissionError as e:
            return False, str(e)

        # Block dangerous flags explicitly
        for val in kwargs.values():
            if isinstance(val, str) and ("--force" in val or "-f" in val):
                return False, "Force flags are not allowed in V1 git operations"

        # A value starting with "-" would be parsed by git as an option:
        # `git diff --output=<path>` writes a file anywhere, yet diff is SAFE.
        for name in ("file_path", "branch_name"):
            if str(kwargs.get(name) or "").startswith("-"):
                return False, f"{name} must not start with '-'"

        file_path = kwargs.get("file_path")
        if file_path:
            try:
                self._guard.validate(Path(repo_path) / str(file_path))
            except PermissionError as e:
                return False, str(e)
        return True, ""

    def classify_risk(self, operation: str, **_: Any) -> RiskLevel:
        if operation in {"status", "diff", "log"}:
            return RiskLevel.SAFE
        return RiskLevel.SENSITIVE  # commit, branch

    async def execute(self, operation: str, repo_path: str, **kwargs: Any) -> ToolResult:
        valid, err = await self.validate(operation=operation, repo_path=repo_path, **kwargs)
        if not valid:
            return ToolResult(success=False, output=None, error=err)

        resolved = self._guard.validate(repo_path)

        try:
            if operation == "status":
                return await self._run(["git", "status", "--short"], cwd=resolved)

            elif operation == "diff":
                file_path = kwargs.get("file_path", "")
                cmd = ["git", "diff"] + (["--", str(file_path)] if file_path else [])
                return await self._run(cmd, cwd=resolved)

            elif operation == "log":
                n = int(kwargs.get("n", 10))
                return await self._run(
                    ["git", "log", f"--max-count={n}", "--oneline"], cwd=resolved
                )

            elif operation == "commit":
                message = kwargs.get("message", "")
                if not message:
                    return ToolResult(success=False, output=None, error="Commit message required")
                # Stage all tracked changes
                await self._run(["git", "add", "-u"], cwd=resolved)
                return await self._run(["git", "commit", "-m", message], cwd=resolved)

            elif operation == "branch":
                branch_name = kwargs.get("branch_name", "")
                if not branch_name:
                    return ToolResult(success=False, output=None, error="Branch name required")
                return await self._run(["git", "checkout", "-b", branch_name], cwd=resolved)

        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))

        return ToolResult(success=False, output=None, error="Unknown operation")

    @staticmethod
    async def _run(cmd: list[str], cwd: Any) -> ToolResult:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode == 0:
            return ToolResult(success=True, output=stdout.decode().strip())
        return ToolResult(
            success=False,
            output=stdout.decode().strip(),
            error=stderr.decode().strip(),
        )
