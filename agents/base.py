"""
Base agent with MCP tool discovery.

Every agent follows a four-step reasoning loop:
  1. PERCEIVE  — read relevant fields from shared state
  2. REASON    — decide what to do
  3. ACT       — discover & invoke MCP tools
  4. UPDATE    — write results back to shared state
"""

from __future__ import annotations
from mcp_tools.registry import MCPRegistry


class BaseAgent:
    """Base class for all Writer's Room agents."""

    name: str = "base"
    capability: str | None = None  # MCP capability filter

    def __init__(self):
        self.registry = MCPRegistry.get_instance()

    # --- MCP dynamic tool discovery ---

    def discover_tools(self) -> list[dict]:
        """Discover available tools from MCP registry at runtime."""
        return self.registry.discover(capability=self.capability)

    def invoke_tool(self, tool_name: str, **kwargs):
        """Invoke an MCP tool by name (discovered at runtime)."""
        return self.registry.invoke(tool_name, **kwargs)

    def log(self, state: dict, message: str):
        """Append a reasoning trace message to state."""
        state.setdefault("messages", [])
        state["messages"].append(f"[{self.name}] {message}")

    def log_error(self, state: dict, message: str):
        """Append an error to state."""
        state.setdefault("errors", [])
        state["errors"].append(f"[{self.name}] {message}")
