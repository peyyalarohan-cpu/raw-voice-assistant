"""Unit tests — Workspace Tool (backfilling pre-existing coverage gap + new input_schema)."""
from __future__ import annotations

import pytest

from raw.security.permissions.classifier import RiskLevel
from raw.security.validation.workspace_guard import WorkspaceGuard
from raw.tools.workspace.workspace_tool import WorkspaceTool


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\nx = 1\n")
    (tmp_path / "README.md").write_text("# Title\n")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.js").write_text("// should be ignored")
    return tmp_path


@pytest.fixture
def tool(workspace):
    guard = WorkspaceGuard(allowed_dirs=[str(workspace)])
    return WorkspaceTool(guard)


class TestWorkspaceToolExecute:
    async def test_scan_lists_files_and_dirs(self, tool, workspace):
        result = await tool.execute(operation="scan", path=str(workspace))
        assert result.success
        assert "main.py" in result.output
        assert "README.md" in result.output

    async def test_scan_excludes_ignored_dirs(self, tool, workspace):
        result = await tool.execute(operation="scan", path=str(workspace))
        assert result.success
        assert "ignored.js" not in result.output

    async def test_analyze_counts_files_and_lines(self, tool, workspace):
        result = await tool.execute(operation="analyze", path=str(workspace))
        assert result.success
        assert result.output["total_files"] >= 2
        assert result.output["by_extension"][".py"] >= 1
        assert result.output["total_lines"] >= 2

    async def test_index_returns_source_files_only(self, tool, workspace):
        result = await tool.execute(operation="index", path=str(workspace))
        assert result.success
        assert "src/main.py".replace("/", "\\") in result.output or "src/main.py" in [
            p.replace("\\", "/") for p in result.output
        ]

    async def test_index_excludes_ignored_dirs(self, tool, workspace):
        result = await tool.execute(operation="index", path=str(workspace))
        assert result.success
        assert not any("node_modules" in p for p in result.output)

    async def test_find_matches_glob_pattern(self, tool, workspace):
        result = await tool.execute(operation="find", path=str(workspace), pattern="*.py")
        assert result.success
        assert any(p.endswith("main.py") for p in result.output)

    async def test_find_without_pattern_fails(self, tool, workspace):
        result = await tool.execute(operation="find", path=str(workspace), pattern="")
        assert not result.success


class TestWorkspaceToolValidate:
    async def test_unknown_operation_fails_validation(self, tool, workspace):
        valid, err = await tool.validate(operation="delete", path=str(workspace))
        assert not valid
        assert "Unknown operation" in err

    async def test_path_outside_workspace_fails(self, tool, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside")
        valid, err = await tool.validate(operation="scan", path=str(outside))
        assert not valid
        assert err


class TestWorkspaceToolRisk:
    def test_all_operations_are_safe(self, tool):
        assert tool.classify_risk(operation="scan") == RiskLevel.SAFE
        assert tool.classify_risk(operation="analyze") == RiskLevel.SAFE
        assert tool.classify_risk(operation="find") == RiskLevel.SAFE


class TestWorkspaceToolSchema:
    def test_input_schema_declares_operation_enum(self, tool):
        schema = tool.input_schema
        assert schema["type"] == "object"
        assert set(schema["properties"]["operation"]["enum"]) == {
            "scan", "analyze", "index", "find"
        }
        assert "path" in schema["properties"]
        assert set(schema["required"]) >= {"operation", "path"}

    def test_to_anthropic_spec_uses_tool_name(self, tool):
        spec = tool.to_anthropic_spec()
        assert spec["name"] == "workspace"
        assert spec["input_schema"] == tool.input_schema
