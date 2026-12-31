"""
RAW Filesystem Tool — read, write, create source files within workspace.
"""
from __future__ import annotations

from typing import Any

import aiofiles

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.workspace_guard import WorkspaceGuard
from raw.tools.registry.base_tool import BaseTool, ToolResult


class FilesystemTool(BaseTool):
    name = "filesystem"
    description = "Read, write, and create source files within the workspace"
    input_schema = {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["read", "write", "create"],
                "description": "Which filesystem operation to perform.",
            },
            "path": {"type": "string", "description": "Workspace-relative or absolute path."},
            "content": {
                "type": "string",
                "description": "File content for write/create (ignored for read).",
            },
        },
        "required": ["action", "path"],
    }

    def __init__(self, workspace_guard: WorkspaceGuard) -> None:
        self._guard = workspace_guard
        self._last_written: dict[str, str | None] = {}  # path → previous content for rollback

    async def validate(self, action: str, path: str, content: str = "") -> tuple[bool, str]:
        if action not in {"read", "write", "create"}:
            return False, f"Unknown action '{action}'. Allowed: read, write, create"
        try:
            self._guard.validate(path)
        except PermissionError as e:
            return False, str(e)
        if action in {"write", "create"} and not content and content != "":
            return False, "Content required for write/create operations"
        return True, ""

    def classify_risk(self, action: str, path: str = "", **_: Any) -> RiskLevel:
        if action == "read":
            return RiskLevel.SAFE
        return RiskLevel.SENSITIVE  # write / create

    async def execute(self, action: str, path: str, content: str = "") -> ToolResult:
        valid, err = await self.validate(action=action, path=path, content=content)
        if not valid:
            return ToolResult(success=False, output=None, error=err)

        resolved = self._guard.validate(path)

        try:
            if action == "read":
                async with aiofiles.open(resolved, encoding="utf-8") as f:
                    data = await f.read()
                return ToolResult(success=True, output=data)

            elif action in {"write", "create"}:
                # Save previous content for rollback
                prev: str | None = None
                if resolved.exists():
                    async with aiofiles.open(resolved, encoding="utf-8") as f:
                        prev = await f.read()
                self._last_written[str(resolved)] = prev

                resolved.parent.mkdir(parents=True, exist_ok=True)
                async with aiofiles.open(resolved, "w", encoding="utf-8") as f:
                    await f.write(content)
                verb = "written" if action == "write" else "created"
                return ToolResult(success=True, output=f"File {verb}: {resolved}")

        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))

        return ToolResult(success=False, output=None, error="Unknown action")

    async def rollback(self, path: str, **_: Any) -> ToolResult:
        resolved = self._guard.validate(path)
        key = str(resolved)
        if key not in self._last_written:
            return ToolResult(success=False, output=None, error="No rollback data available")
        prev = self._last_written.pop(key)
        if prev is None:
            # File didn't exist before — delete it
            resolved.unlink(missing_ok=True)
            return ToolResult(
                success=True, output=f"Rollback: deleted {resolved}", rolled_back=True
            )
        async with aiofiles.open(resolved, "w", encoding="utf-8") as f:
            await f.write(prev)
        return ToolResult(success=True, output=f"Rollback: restored {resolved}", rolled_back=True)
