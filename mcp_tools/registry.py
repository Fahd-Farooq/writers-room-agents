"""
MCP (Model Context Protocol) Tool Registry.

All agent tools are registered here with structured JSON schemas and
discovered dynamically at runtime — no hardcoded API calls allowed.
Agents query the registry to find available tools, then invoke them
through the registry interface.
"""

from __future__ import annotations
import json
from typing import Any, Callable


class MCPTool:
    """A single tool registered in the MCP registry."""

    def __init__(
        self,
        name: str,
        description: str,
        input_schema: dict,
        handler: Callable[..., Any],
    ):
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.handler = handler

    def to_schema(self) -> dict:
        """Return the MCP-compliant tool schema for discovery."""
        return {
            "name": self.name,
            "description": self.description,
            "inputSchema": {
                "type": "object",
                **self.input_schema,
            },
        }

    def invoke(self, **kwargs) -> Any:
        """Execute the tool with the given arguments."""
        return self.handler(**kwargs)


class MCPRegistry:
    """
    Central MCP tool registry.

    Agents MUST discover tools through this registry at runtime:
        registry = MCPRegistry.get_instance()
        tools = registry.discover(capability="script")
        result = registry.invoke("generate_script_segment", prompt=...)

    This enforces the MCP constraint: no hardcoded tool references.
    """

    _instance: MCPRegistry | None = None

    def __init__(self):
        self._tools: dict[str, MCPTool] = {}
        self._capabilities: dict[str, list[str]] = {}  # capability -> [tool_names]

    @classmethod
    def get_instance(cls) -> MCPRegistry:
        """Singleton access to the global MCP registry."""
        if cls._instance is None:
            cls._instance = MCPRegistry()
        return cls._instance

    @classmethod
    def reset(cls):
        """Reset the singleton (for testing)."""
        cls._instance = None

    # --- Registration ---

    def register(
        self,
        name: str,
        description: str,
        input_schema: dict,
        handler: Callable[..., Any],
        capabilities: list[str] | None = None,
    ):
        """Register a tool with the MCP registry."""
        tool = MCPTool(name, description, input_schema, handler)
        self._tools[name] = tool
        for cap in capabilities or []:
            self._capabilities.setdefault(cap, []).append(name)

    # --- Discovery (runtime) ---

    def list_tools(self) -> list[dict]:
        """List all registered tool schemas (MCP tools/list)."""
        return [t.to_schema() for t in self._tools.values()]

    def discover(self, capability: str | None = None) -> list[dict]:
        """
        Discover tools, optionally filtered by capability.
        Returns list of tool schemas an agent can choose from.
        """
        if capability is None:
            return self.list_tools()
        names = self._capabilities.get(capability, [])
        return [self._tools[n].to_schema() for n in names if n in self._tools]

    def get_tool_schema(self, name: str) -> dict | None:
        """Get schema for a specific tool."""
        tool = self._tools.get(name)
        return tool.to_schema() if tool else None

    # --- Invocation ---

    def invoke(self, tool_name: str, **kwargs) -> Any:
        """
        Invoke a tool by name with keyword arguments.
        Raises KeyError if tool is not found in the registry.
        """
        if tool_name not in self._tools:
            raise KeyError(
                f"Tool '{tool_name}' not found in MCP registry. "
                f"Available: {list(self._tools.keys())}"
            )
        return self._tools[tool_name].invoke(**kwargs)
