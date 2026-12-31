"""
RAW OS Guard.
Enforces allowlists on OS-level actions (launching apps, opening paths/URLs) —
the same least-privilege principle as WorkspaceGuard, applied to the OS
surface instead of the filesystem-read/write surface.

Trust model: `allowed_apps` is curated in config, so a name that resolves
there is trusted outright — no blocklist check applies to it (Chrome, for
instance, legitimately lives under "C:/Program Files", which OSGuard blocks
for `validate_path`). `validate_path`/`validate_url` deal with values that
originate from a spoken/typed command, so they get both an allowlist check
and the shared system blocklist for defense in depth.
"""
from __future__ import annotations

from pathlib import Path
from urllib.parse import urlsplit

from raw.security.validation._system_blocklist import SYSTEM_BLOCKED

_ALLOWED_URL_SCHEMES = {"http", "https"}


class OSViolationError(PermissionError):
    """Raised when an OS action attempt violates the allowlist policy."""


class OSGuard:
    """Validates app names, URLs, and paths for OS-level tool actions."""

    def __init__(
        self,
        allowed_apps: dict[str, str] | None = None,
        allowed_paths: list[str] | None = None,
        extra_blocked: list[str] | None = None,
    ) -> None:
        self._apps = {name.lower(): command for name, command in (allowed_apps or {}).items()}
        self._allowed_paths = [
            Path(d).expanduser().resolve() for d in (allowed_paths or [])
        ]
        blocked = SYSTEM_BLOCKED + (extra_blocked or [])
        self._blocked = [Path(d).expanduser().resolve() for d in blocked if self._can_resolve(d)]

    @staticmethod
    def _can_resolve(p: str) -> bool:
        try:
            Path(p).expanduser().resolve()
            return True
        except Exception:
            return False

    def resolve_app(self, name: str) -> str:
        """
        Resolve a spoken app name to its configured executable/command.
        Raises OSViolationError if the name isn't in the allowlist.
        """
        command = self._apps.get(name.strip().lower())
        if command is None:
            raise OSViolationError(
                f"'{name}' is not an allowlisted application. "
                f"Allowed: {', '.join(sorted(self._apps)) or '(none configured)'}"
            )
        return command

    def validate_url(self, url: str) -> str:
        """Validate a URL's scheme and return it unchanged. Only http/https allowed."""
        scheme = urlsplit(url).scheme.lower()
        if scheme not in _ALLOWED_URL_SCHEMES:
            raise OSViolationError(
                f"URL scheme '{scheme or '(none)'}' is not allowed. "
                f"Allowed: {', '.join(sorted(_ALLOWED_URL_SCHEMES))}"
            )
        return url

    def validate_path(self, path: str | Path) -> Path:
        """
        Validate a filesystem path for opening (e.g. in Explorer) and return
        the resolved absolute Path. Raises OSViolationError on any violation.
        """
        resolved = Path(path).expanduser().resolve()

        for blocked in self._blocked:
            try:
                resolved.relative_to(blocked)
                raise OSViolationError(
                    f"Access denied: '{resolved}' is inside a protected directory '{blocked}'"
                )
            except ValueError:
                pass  # Not relative to this blocked dir — continue

        # Unlike WorkspaceGuard (default-allow when no allowlist is configured),
        # this is default-deny: opening OS paths outside the coding workspace
        # is the riskier, less-scoped action, so an empty allowlist means "opt
        # out of this feature entirely" rather than "no restriction."
        if not self._allowed_paths:
            raise OSViolationError("No OS-allowed paths are configured")

        for allowed in self._allowed_paths:
            try:
                resolved.relative_to(allowed)
                return resolved
            except ValueError:
                pass
        raise OSViolationError(
            f"Access denied: '{resolved}' is not inside any allowed OS path"
        )

    def is_app_allowed(self, name: str) -> bool:
        return name.strip().lower() in self._apps
