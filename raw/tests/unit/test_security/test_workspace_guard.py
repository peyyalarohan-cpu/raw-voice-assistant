"""Unit tests — Workspace Guard."""
import pytest
from pathlib import Path
from raw.security.validation.workspace_guard import WorkspaceGuard, WorkspaceViolationError


class TestWorkspaceGuard:
    def test_allowed_dir_passes(self, tmp_path):
        guard = WorkspaceGuard(allowed_dirs=[str(tmp_path)])
        target = tmp_path / "src" / "main.py"
        target.parent.mkdir()
        resolved = guard.validate(str(target))
        assert resolved == target.resolve()

    def test_path_outside_allowed_raises(self, tmp_path):
        allowed = tmp_path / "workspace"
        allowed.mkdir()
        guard = WorkspaceGuard(allowed_dirs=[str(allowed)])
        outside = tmp_path / "secret.txt"
        with pytest.raises(WorkspaceViolationError):
            guard.validate(str(outside))

    def test_blocked_ssh_raises(self):
        guard = WorkspaceGuard(allowed_dirs=[])
        with pytest.raises(WorkspaceViolationError):
            guard.validate("~/.ssh/id_rsa")

    def test_blocked_aws_raises(self):
        guard = WorkspaceGuard(allowed_dirs=[])
        with pytest.raises(WorkspaceViolationError):
            guard.validate("~/.aws/credentials")

    def test_path_traversal_raises(self, tmp_path):
        allowed = tmp_path / "workspace"
        allowed.mkdir()
        guard = WorkspaceGuard(allowed_dirs=[str(allowed)])
        traversal = str(allowed / ".." / "outside.txt")
        with pytest.raises(WorkspaceViolationError):
            guard.validate(traversal)

    def test_no_allowed_dirs_accepts_safe_path(self, tmp_path):
        guard = WorkspaceGuard(allowed_dirs=[])
        # Without restrictions, only blocked dirs should fail
        resolved = guard.validate(str(tmp_path / "file.py"))
        assert resolved is not None

    def test_is_allowed_returns_false_for_blocked(self):
        guard = WorkspaceGuard()
        assert guard.is_allowed("~/.ssh/id_rsa") is False

    def test_add_allowed_dir_expands_permissions(self, tmp_path):
        guard = WorkspaceGuard(allowed_dirs=[str(tmp_path / "old")])
        new_dir = tmp_path / "new"
        new_dir.mkdir()
        guard.add_allowed_dir(str(new_dir))
        resolved = guard.validate(str(new_dir / "file.py"))
        assert resolved is not None
