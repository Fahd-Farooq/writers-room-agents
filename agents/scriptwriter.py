"""
Scriptwriter Agent

Role: Transform abstract prompts into structured, production-ready scripts.

Responsibilities:
  - Scene segmentation
  - Dialogue generation
  - Visual cue injection
  - Character consistency enforcement

Reasoning Loop:
  1. PERCEIVE  — read user prompt from state
  2. REASON    — interpret prompt, plan scene decomposition
  3. ACT       — discover 'generate_script_segment' via MCP, invoke it
  4. UPDATE    — write raw_script + scene_manifest to state
"""

from __future__ import annotations
from datetime import datetime
from agents.base import BaseAgent


class ScriptwriterAgent(BaseAgent):
    name = "scriptwriter"
    capability = "script"

    def run(self, state: dict) -> dict:
        # ---- 1. PERCEIVE ----
        prompt = state.get("user_input", "")
        self.log(state, f"PERCEIVE: Received prompt ({len(prompt)} chars)")

        # ---- 2. REASON ----
        self.log(state, "REASON: Planning multi-scene screenplay generation")
        available_tools = self.discover_tools()
        tool_names = [t["name"] for t in available_tools]
        self.log(state, f"REASON: Discovered MCP tools: {tool_names}")

        # Select the right tool
        if "generate_script_segment" not in tool_names:
            self.log_error(state, "generate_script_segment not found in MCP registry")
            return state

        # ---- 3. ACT ----
        self.log(state, "ACT: Invoking generate_script_segment via MCP")
        result = self.invoke_tool("generate_script_segment", prompt=prompt, num_scenes=3)

        raw_script = result.get("raw_script", "")
        scenes = result.get("scenes", [])
        self.log(state, f"ACT: Generated {len(scenes)} scenes")

        # ---- 4. UPDATE ----
        state["raw_script"] = raw_script
        state["scene_manifest"] = {
            "title": _extract_title(prompt),
            "generated_at": datetime.now().isoformat(),
            "mode": "autonomous",
            "scenes": scenes,
        }
        self.log(state, "UPDATE: State updated with raw_script and scene_manifest")

        return state


def _extract_title(prompt: str) -> str:
    """Derive a title from the first line of the prompt."""
    first_line = prompt.strip().split("\n")[0][:80]
    return first_line.title() if first_line else "Untitled"
