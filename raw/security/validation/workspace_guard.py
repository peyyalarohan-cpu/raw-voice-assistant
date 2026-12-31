"""
RAW Workspace Guard.
Enforces allowlist/blocklist on all path access — principle of least privilege.
"""
from __future__ import annotations

import os
from pathlib import Path

from raw.security.validation._system_blocklist import SYSTEM_BLOCKED


class WorkspaceViolationError(PermissionError):
    """Raised when a path access attempt violates workspace policy."""


class WorkspaceGuard:
    """
    Validates file paths against allowed directories and blocked directories.
    No path traversal, no access to system/credential directories.
    """

    # Always-blocked regardless of config
    _SYSTEM_BLOCKED = SYSTEM_BLOCKED

    def __init__(
        self,
        allowed_dirs: list[str] | None = None,
        extra_blocked: list[str] | None = None,
    ) -> None:
        self._allowed = [Path(d).expanduser().resolve() for d in (allowed_dirs or [])]
        blocked = self._SYSTEM_BLOCKED + (extra_blocked or [])
        self._blocked = [Path(d).expanduser().resolve() for d in blocked if self._can_resolve(d)]

    @staticmethod
    def _can_resolve(p: str) -> bool:
        try:
            Path(p).expanduser().resolve()
            return True
        except Exception:
            return False

    def validate(self, path: str | Path) -> Path:
        """
        Validate a path and return the resolved absolute Path.
        Raises WorkspaceViolationError on any violation.
        """
        resolved = Path(path).expanduser().resolve()

        # Check blocked directories first (highest priority)
        for blocked in self._blocked:
            try:
                resolved.relative_to(blocked)
                raise WorkspaceViolationError(
                    f"Access denied: '{resolved}' is inside a protected directory '{blocked}'"
                )
            except ValueError:
                pass  # Not relative to this blocked dir — continue

        # Check path traversal (resolved path must not escape via ..)
        str_resolved = str(resolved)
        if ".." in str(path):
            # Re-check: if after resolution it stays the same, traversal was resolved safely
            # But we still flag suspicious patterns
            raise WorkspaceViolationError(
                f"Path traversal detected in: '{path}'"
            )

        # If allowed dirs are configured, path must be inside one of them
        if self._allowed:
            for allowed in self._allowed:
                try:
                    resolved.relative_to(allowed)
                    return resolved
                except ValueError:
                    pass
            raise WorkspaceViolationError(
                f"Access denied: '{resolved}' is not inside any allowed workspace directory"
            )

        return resolved

    def add_allowed_dir(self, path: str | Path) -> None:
        resolved = Path(path).expanduser().resolve()
        if resolved not in self._allowed:
            self._allowed.append(resolved)

    def is_allowed(self, path: str | Path) -> bool:
        try:
            self.validate(path)
            return True
        except WorkspaceViolationError:
            return False
