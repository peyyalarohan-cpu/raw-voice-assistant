"""
RAW Tool Registry — plugin-style tool registration and lookup.
"""
from __future__ import annotations

from typing import Any

from raw.tools.registry.base_tool import BaseTool


class ToolRegistry:
    """Central registry for all RAW tools. V2 tools drop in without changes."""

    def __init__(self) -> None:
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered")
        return self._tools[name]

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def all(self) -> list[BaseTool]:
        return list(self._tools.values())

    def schemas(self) -> list[dict[str, Any]]:
        """Anthropic tool-use specs for every registered tool, in registration order."""
        return [tool.to_anthropic_spec() for tool in self.all()]
