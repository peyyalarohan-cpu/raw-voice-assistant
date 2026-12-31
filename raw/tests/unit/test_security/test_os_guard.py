"""Unit tests — OS Guard."""
from __future__ import annotations

import pytest

from raw.security.validation.os_guard import OSGuard, OSViolationError


class TestResolveApp:
    def test_allowed_app_resolves(self):
        guard = OSGuard(allowed_apps={"chrome": "C:/apps/chrome.exe"})
        assert guard.resolve_app("chrome") == "C:/apps/chrome.exe"

    def test_resolve_is_case_insensitive(self):
        guard = OSGuard(allowed_apps={"chrome": "C:/apps/chrome.exe"})
        assert guard.resolve_app("Chrome") == "C:/apps/chrome.exe"

    def test_unknown_app_raises(self):
        guard = OSGuard(allowed_apps={"chrome": "C:/apps/chrome.exe"})
        with pytest.raises(OSViolationError):
            guard.resolve_app("random_tool")

    def test_is_app_allowed(self):
        guard = OSGuard(allowed_apps={"chrome": "C:/apps/chrome.exe"})
        assert guard.is_app_allowed("chrome") is True
        assert guard.is_app_allowed("random_tool") is False


class TestValidateUrl:
    def test_http_allowed(self):
        guard = OSGuard()
        assert guard.validate_url("http://example.com") == "http://example.com"

    def test_https_allowed(self):
        guard = OSGuard()
        assert guard.validate_url("https://example.com") == "https://example.com"

    def test_file_scheme_rejected(self):
        guard = OSGuard()
        with pytest.raises(OSViolationError):
            guard.validate_url("file:///etc/passwd")

    def test_javascript_scheme_rejected(self):
        guard = OSGuard()
        with pytest.raises(OSViolationError):
            guard.validate_url("javascript:alert(1)")

    def test_no_scheme_rejected(self):
        guard = OSGuard()
        with pytest.raises(OSViolationError):
            guard.validate_url("example.com")


class TestValidatePath:
    def test_allowed_path_passes(self, tmp_path):
        allowed = tmp_path / "Desktop"
        allowed.mkdir()
        guard = OSGuard(allowed_paths=[str(allowed)])
        resolved = guard.validate_path(str(allowed / "notes.txt"))
        assert resolved == (allowed / "notes.txt").resolve()

    def test_path_outside_allowlist_raises(self, tmp_path):
        allowed = tmp_path / "Desktop"
        allowed.mkdir()
        outside = tmp_path / "secret"
        guard = OSGuard(allowed_paths=[str(allowed)])
        with pytest.raises(OSViolationError):
            guard.validate_path(str(outside))

    def test_empty_allowlist_denies_by_default(self, tmp_path):
        guard = OSGuard(allowed_paths=[])
        with pytest.raises(OSViolationError):
            guard.validate_path(str(tmp_path / "anything.txt"))

    def test_blocked_dir_wins_even_if_under_allowed_parent(self, tmp_path):
        # ~/.ssh living under an otherwise-allowed root must still be blocked.
        allowed = tmp_path
        ssh = tmp_path / ".ssh"
        ssh.mkdir()
        guard = OSGuard(allowed_paths=[str(allowed)], extra_blocked=[str(ssh)])
        with pytest.raises(OSViolationError):
            guard.validate_path(str(ssh / "id_rsa"))

    def test_system_blocklist_applies(self):
        guard = OSGuard(allowed_paths=["~/"])
        with pytest.raises(OSViolationError):
            guard.validate_path("~/.ssh/id_rsa")
