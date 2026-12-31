"""
RAW Workspace Tool — repository scanning, project analysis, file indexing.
"""
from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Any

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.workspace_guard import WorkspaceGuard
from raw.tools.registry.base_tool import BaseTool, ToolResult

# File extensions to include in workspace index
SOURCE_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".java", ".kt", ".go",
    ".rs", ".cpp", ".c", ".h", ".cs", ".rb", ".php", ".swift",
    ".scala", ".r", ".sql", ".sh", ".yaml", ".yml", ".json",
    ".toml", ".md", ".txt",
}

IGNORED_DIRS = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".mypy_cache", ".ruff_cache", "dist", "build", "target",
    ".idea", ".vscode",
}


class WorkspaceTool(BaseTool):
    name = "workspace"
    description = "Repository scanning, project analysis, and file indexing"
    input_schema = {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["scan", "analyze", "index", "find"],
                "description": "Which read-only workspace operation to perform.",
            },
            "path": {"type": "string", "description": "Root path to operate on."},
            "pattern": {
                "type": "string",
                "description": "Glob pattern to match (operation=find).",
            },
        },
        "required": ["operation", "path"],
    }

    def __init__(self, workspace_guard: WorkspaceGuard) -> None:
        self._guard = workspace_guard

    async def validate(self, operation: str, path: str, **_: Any) -> tuple[bool, str]:
        if operation not in {"scan", "analyze", "index", "find"}:
            return False, f"Unknown operation '{operation}'"
        try:
            self._guard.validate(path)
        except PermissionError as e:
            return False, str(e)
        return True, ""

    def classify_risk(self, **_: Any) -> RiskLevel:
        return RiskLevel.SAFE  # All workspace ops are read-only

    async def execute(self, operation: str, path: str, **kwargs: Any) -> ToolResult:
        valid, err = await self.validate(operation=operation, path=path)
        if not valid:
            return ToolResult(success=False, output=None, error=err)

        resolved = self._guard.validate(path)

        try:
            if operation == "scan":
                return await self._scan(resolved)
            elif operation == "analyze":
                return await self._analyze(resolved)
            elif operation == "index":
                return await self._index(resolved)
            elif operation == "find":
                pattern = kwargs.get("pattern", "")
                return await self._find(resolved, pattern)
        except Exception as e:
            return ToolResult(success=False, output=None, error=str(e))

        return ToolResult(success=False, output=None, error="Unknown operation")

    async def _scan(self, root: Path) -> ToolResult:
        """Return a directory tree summary."""
        lines: list[str] = []
        for item in sorted(root.rglob("*")):
            if any(p in item.parts for p in IGNORED_DIRS):
                continue
            rel = item.relative_to(root)
            indent = "  " * (len(rel.parts) - 1)
            lines.append(f"{indent}{'📁 ' if item.is_dir() else '📄 '}{item.name}")
        return ToolResult(success=True, output="\n".join(lines[:500]))  # cap output

    async def _analyze(self, root: Path) -> ToolResult:
        """Return project statistics."""
        stats: dict[str, Any] = {"total_files": 0, "by_extension": {}, "total_lines": 0}
        for f in root.rglob("*"):
            if f.is_file() and not any(p in f.parts for p in IGNORED_DIRS):
                ext = f.suffix.lower()
                stats["total_files"] += 1
                stats["by_extension"][ext] = stats["by_extension"].get(ext, 0) + 1
                if ext in SOURCE_EXTENSIONS:
                    with contextlib.suppress(Exception):
                        stats["total_lines"] += sum(1 for _ in f.open("r", errors="ignore"))
        return ToolResult(success=True, output=stats)

    async def _index(self, root: Path) -> ToolResult:
        """Return list of all source files."""
        files = [
            str(f.relative_to(root))
            for f in sorted(root.rglob("*"))
            if f.is_file()
            and f.suffix.lower() in SOURCE_EXTENSIONS
            and not any(p in f.parts for p in IGNORED_DIRS)
        ]
        return ToolResult(success=True, output=files)

    async def _find(self, root: Path, pattern: str) -> ToolResult:
        """Find files matching a glob pattern."""
        if not pattern:
            return ToolResult(success=False, output=None, error="Pattern required for find")
        matches = [
            str(f.relative_to(root))
            for f in root.rglob(pattern)
            if not any(p in f.parts for p in IGNORED_DIRS)
        ]
        return ToolResult(success=True, output=matches)
