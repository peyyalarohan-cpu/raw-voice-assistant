"""Unit tests — Git Tool (backfilling pre-existing coverage gap + new input_schema)."""
from __future__ import annotations

import subprocess

import pytest

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.workspace_guard import WorkspaceGuard
from raw.tools.git.git_tool import ALLOWED_OPERATIONS, GitTool


@pytest.fixture
def repo(tmp_path):
    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"], cwd=tmp_path, check=True
    )
    subprocess.run(["git", "config", "user.name", "Test"], cwd=tmp_path, check=True)
    return tmp_path


@pytest.fixture
def tool(repo):
    guard = WorkspaceGuard(allowed_dirs=[str(repo)])
    return GitTool(guard)


class TestGitToolExecute:
    async def test_status_on_clean_repo(self, tool, repo):
        result = await tool.execute(operation="status", repo_path=str(repo))
        assert result.success
        assert result.output == ""

    async def test_status_shows_untracked_file(self, tool, repo):
        (repo / "new.txt").write_text("hi")
        result = await tool.execute(operation="status", repo_path=str(repo))
        assert result.success
        assert "new.txt" in result.output

    async def test_diff_runs_successfully(self, tool, repo):
        result = await tool.execute(operation="diff", repo_path=str(repo))
        assert result.success

    async def test_diff_can_be_limited_to_one_file(self, tool, repo):
        for name in ("a.txt", "b.txt"):
            (repo / name).write_text("old\n")
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        await tool.execute(operation="commit", repo_path=str(repo), message="init commit")
        for name in ("a.txt", "b.txt"):
            (repo / name).write_text("new\n")
        result = await tool.execute(operation="diff", repo_path=str(repo), file_path="a.txt")
        assert result.success
        assert "a.txt" in result.output
        assert "b.txt" not in result.output

    async def test_diff_rejects_git_options_as_file_path(self, tool, repo, tmp_path_factory):
        target = tmp_path_factory.mktemp("outside") / "written.txt"
        result = await tool.execute(
            operation="diff", repo_path=str(repo), file_path=f"--output={target}"
        )
        assert not result.success
        assert not target.exists()

    async def test_diff_rejects_file_outside_workspace(self, tool, repo, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside") / "secret.txt"
        result = await tool.execute(
            operation="diff", repo_path=str(repo), file_path=str(outside)
        )
        assert not result.success

    async def test_commit_creates_commit(self, tool, repo):
        (repo / "a.txt").write_text("hello")
        subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
        result = await tool.execute(operation="commit", repo_path=str(repo), message="init commit")
        assert result.success

    async def test_commit_without_message_fails(self, tool, repo):
        result = await tool.execute(operation="commit", repo_path=str(repo), message="")
        assert not result.success
        assert result.error is not None and "message" in result.error.lower()

    async def test_log_after_commit_shows_message(self, tool, repo):
        (repo / "a.txt").write_text("hello")
        subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
        await tool.execute(operation="commit", repo_path=str(repo), message="init commit")
        result = await tool.execute(operation="log", repo_path=str(repo))
        assert result.success
        assert "init commit" in result.output

    async def test_branch_creates_branch(self, tool, repo):
        (repo / "a.txt").write_text("hello")
        subprocess.run(["git", "add", "a.txt"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True)
        result = await tool.execute(
            operation="branch", repo_path=str(repo), branch_name="feature/x"
        )
        assert result.success

    async def test_branch_without_name_fails(self, tool, repo):
        result = await tool.execute(operation="branch", repo_path=str(repo), branch_name="")
        assert not result.success

    async def test_disallowed_operation_fails(self, tool, repo):
        result = await tool.execute(operation="push", repo_path=str(repo))
        assert not result.success


class TestGitToolValidate:
    async def test_disallowed_operation_fails_validation(self, tool, repo):
        valid, err = await tool.validate(operation="push", repo_path=str(repo))
        assert not valid
        assert "not allowed" in err

    async def test_force_flag_in_kwargs_rejected(self, tool, repo):
        valid, _ = await tool.validate(operation="commit", repo_path=str(repo), message="x --force")
        assert not valid

    async def test_path_outside_workspace_fails(self, tool, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside")
        valid, err = await tool.validate(operation="status", repo_path=str(outside))
        assert not valid
        assert err


class TestGitToolRisk:
    def test_read_only_operations_are_safe(self, tool):
        assert tool.classify_risk(operation="status") == RiskLevel.SAFE
        assert tool.classify_risk(operation="diff") == RiskLevel.SAFE
        assert tool.classify_risk(operation="log") == RiskLevel.SAFE

    def test_mutating_operations_are_sensitive(self, tool):
        assert tool.classify_risk(operation="commit") == RiskLevel.SENSITIVE
        assert tool.classify_risk(operation="branch") == RiskLevel.SENSITIVE


class TestGitToolSchema:
    def test_input_schema_declares_operation_enum(self, tool):
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert set(schema["properties"]["operation"]["enum"]) == ALLOWED_OPERATIONS
        assert "repo_path" in schema["properties"]
        assert set(schema["required"]) >= {"operation", "repo_path"}

    def test_to_anthropic_spec_uses_tool_name(self, tool):
        spec = tool.to_anthropic_spec()
        assert spec["name"] == "git"
        assert spec["input_schema"] == tool.input_schema
