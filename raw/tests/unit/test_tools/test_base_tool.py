"""Unit tests — BaseTool: JSON-Schema advertisement for the agent tool-use loop."""
from __future__ import annotations

from raw.security.permissions.classifier import RiskLevel
from raw.tools.registry.base_tool import BaseTool, ToolResult


class _EchoTool(BaseTool):
    name = "echo"
    description = "Echoes the given message back."
    input_schema = {
        "type": "object",
        "properties": {"message": {"type": "string"}},
        "required": ["message"],
    }

    async def execute(self, **kwargs: object) -> ToolResult:
        return ToolResult(success=True, output=kwargs.get("message"))

    async def validate(self, **kwargs: object) -> tuple[bool, str]:
        return ("message" in kwargs, "message is required")

    def classify_risk(self, **kwargs: object) -> RiskLevel:
        return RiskLevel.SAFE


class _NoSchemaTool(BaseTool):
    name = "bare"
    description = "A tool that never declared an input_schema."

    async def execute(self, **kwargs: object) -> ToolResult:
        return ToolResult(success=True, output=None)

    async def validate(self, **kwargs: object) -> tuple[bool, str]:
        return (True, "")

    def classify_risk(self, **kwargs: object) -> RiskLevel:
        return RiskLevel.SAFE


class TestBaseToolSchema:
    def test_input_schema_defaults_to_empty_object_schema(self) -> None:
        tool = _NoSchemaTool()
        assert tool.input_schema == {}

    def test_to_anthropic_spec_shape(self) -> None:
        tool = _EchoTool()
        spec = tool.to_anthropic_spec()
        assert spec == {
            "name": "echo",
            "description": "Echoes the given message back.",
            "input_schema": {
                "type": "object",
                "properties": {"message": {"type": "string"}},
                "required": ["message"],
            },
        }

    def test_to_anthropic_spec_uses_tool_name_and_description(self) -> None:
        tool = _NoSchemaTool()
        spec = tool.to_anthropic_spec()
        assert spec["name"] == "bare"
        assert spec["description"] == "A tool that never declared an input_schema."
