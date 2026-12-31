"""Unit tests — ToolRegistry: registration, lookup, and Anthropic tool schemas."""
from __future__ import annotations

import pytest

from raw.security.permissions.classifier import RiskLevel
from raw.tools.registry.base_tool import BaseTool, ToolResult
from raw.tools.registry.tool_registry import ToolRegistry


class _StubTool(BaseTool):
    name = "stub"
    description = "A stub tool for registry tests."
    input_schema = {"type": "object", "properties": {}}

    async def execute(self, **kwargs: object) -> ToolResult:
        return ToolResult(success=True, output=None)

    async def validate(self, **kwargs: object) -> tuple[bool, str]:
        return (True, "")

    def classify_risk(self, **kwargs: object) -> RiskLevel:
        return RiskLevel.SAFE


class TestToolRegistry:
    def test_register_and_get(self) -> None:
        registry = ToolRegistry()
        tool = _StubTool()
        registry.register(tool)
        assert registry.get("stub") is tool

    def test_get_unregistered_raises_keyerror(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(KeyError):
            registry.get("missing")

    def test_list_tools_returns_registered_names(self) -> None:
        registry = ToolRegistry()
        registry.register(_StubTool())
        assert registry.list_tools() == ["stub"]

    def test_schemas_returns_anthropic_spec_per_tool(self) -> None:
        registry = ToolRegistry()
        registry.register(_StubTool())
        schemas = registry.schemas()
        assert schemas == [
            {
                "name": "stub",
                "description": "A stub tool for registry tests.",
                "input_schema": {"type": "object", "properties": {}},
            }
        ]

    def test_schemas_empty_when_no_tools_registered(self) -> None:
        registry = ToolRegistry()
        assert registry.schemas() == []
