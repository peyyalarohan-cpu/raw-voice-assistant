"""Unit tests — Filesystem Tool."""
import pytest
from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.workspace_guard import WorkspaceGuard
from raw.tools.filesystem.filesystem_tool import FilesystemTool


@pytest.fixture
def workspace(tmp_path):
    return tmp_path


@pytest.fixture
def tool(workspace):
    guard = WorkspaceGuard(allowed_dirs=[str(workspace)])
    return FilesystemTool(guard)


class TestFilesystemTool:
    async def test_read_existing_file(self, tool, workspace):
        f = workspace / "hello.py"
        f.write_text("print('hello')")
        result = await tool.execute(action="read", path=str(f))
        assert result.success
        assert "print('hello')" in result.output

    async def test_read_nonexistent_file_fails(self, tool, workspace):
        result = await tool.execute(action="read", path=str(workspace / "ghost.py"))
        assert not result.success

    async def test_write_creates_file(self, tool, workspace):
        f = workspace / "new.py"
        result = await tool.execute(action="write", path=str(f), content="x = 1")
        assert result.success
        assert f.read_text() == "x = 1"

    async def test_create_makes_file(self, tool, workspace):
        f = workspace / "sub" / "created.py"
        result = await tool.execute(action="create", path=str(f), content="y = 2")
        assert result.success
        assert f.exists()

    async def test_write_outside_workspace_fails(self, tool, tmp_path):
        outside = tmp_path.parent / "secret.txt"
        result = await tool.execute(action="write", path=str(outside), content="bad")
        assert not result.success

    async def test_rollback_restores_previous_content(self, tool, workspace):
        f = workspace / "rollback.py"
        f.write_text("original")
        await tool.execute(action="write", path=str(f), content="modified")
        assert f.read_text() == "modified"
        rollback_result = await tool.rollback(path=str(f))
        assert rollback_result.rolled_back
        assert f.read_text() == "original"

    def test_read_is_safe_risk(self, tool):
        assert tool.classify_risk(action="read") == RiskLevel.SAFE

    def test_write_is_sensitive_risk(self, tool):
        assert tool.classify_risk(action="write") == RiskLevel.SENSITIVE

    async def test_invalid_action_fails_validation(self, tool, workspace):
        valid, err = await tool.validate(action="delete", path=str(workspace))
        assert not valid
        assert "Unknown action" in err

    def test_input_schema_declares_action_and_path(self, tool):
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert set(schema["properties"]) >= {"action", "path", "content"}
        assert schema["properties"]["action"]["enum"] == ["read", "write", "create"]
        assert set(schema["required"]) >= {"action", "path"}

    def test_to_anthropic_spec_uses_tool_name(self, tool):
        spec = tool.to_anthropic_spec()
        assert spec["name"] == "filesystem"
        assert spec["input_schema"] == tool.input_schema
