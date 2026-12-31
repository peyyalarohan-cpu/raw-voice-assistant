"""
RAW Tool Framework — Base class every tool must implement.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from raw.security.permissions.classifier import RiskLevel


@dataclass
class ToolResult:
    success: bool
    output: Any
    error: str | None = None
    rolled_back: bool = False


class BaseTool(ABC):
    """
    All RAW tools inherit from this class.
    Plugin contract: execute, validate, classify_risk, rollback.
    """

    name: str = ""
    description: str = ""
    # JSON Schema for the kwargs `execute`/`validate` accept, in the shape the
    # Anthropic tool-use API expects (an object schema with "properties").
    # Empty dict = tool takes no structured input. Populate this so the tool
    # can be advertised to Claude's tool-use loop via to_anthropic_spec().
    input_schema: dict[str, Any] = {}

    @abstractmethod
    async def execute(self, **kwargs: Any) -> ToolResult:
        """Execute the tool action."""

    @abstractmethod
    async def validate(self, **kwargs: Any) -> tuple[bool, str]:
        """
        Validate inputs before execution.
        Returns (is_valid, error_message).
        """

    @abstractmethod
    def classify_risk(self, **kwargs: Any) -> RiskLevel:
        """Return the risk level of this operation given the inputs."""

    async def rollback(self, **kwargs: Any) -> ToolResult:
        """
        Attempt to undo the last execute() call.
        Default: not supported.
        """
        return ToolResult(
            success=False,
            output=None,
            error=f"Rollback not supported for tool '{self.name}'",
        )

    def to_anthropic_spec(self) -> dict[str, Any]:
        """Advertise this tool to the Anthropic SDK tool-use loop."""
        return {
            "name": self.name,
            "description": self.description,
            "input_schema": self.input_schema,
        }
