"""
Character Designer Agent

Role: Extracts and formalizes character identities from the script.

Outputs:
  - Name, personality traits, appearance description, reference style

Key Feature:
  - Maintains identity consistency across scenes

MCP Tools (discovered at runtime):
  - extract_characters
  - commit_memory

Reasoning Loop:
  1. PERCEIVE  — read scene_manifest from state
  2. REASON    — discover character tools via MCP, plan extraction
  3. ACT       — invoke extract_characters, then commit each to memory
  4. UPDATE    — write characters + character_db to state
"""

from __future__ import annotations
import json
from datetime import datetime
from agents.base import BaseAgent


class CharacterDesignerAgent(BaseAgent):
    name = "character_designer"
    capability = "character"

    def run(self, state: dict) -> dict:
        # ---- 1. PERCEIVE ----
        manifest = state.get("scene_manifest", {})
        scenes = manifest.get("scenes", [])
        self.log(state, f"PERCEIVE: Processing {len(scenes)} scenes for character extraction")

        # ---- 2. REASON ----
        available_tools = self.discover_tools()
        tool_names = [t["name"] for t in available_tools]
        self.log(state, f"REASON: Discovered MCP tools: {tool_names}")

        # Also discover memory tools
        memory_tools = self.registry.discover(capability="memory")
        mem_tool_names = [t["name"] for t in memory_tools]
        self.log(state, f"REASON: Memory tools available: {mem_tool_names}")

        if "extract_characters" not in tool_names:
            self.log_error(state, "extract_characters not found in MCP registry")
            return state

        # ---- 3. ACT ----
        self.log(state, "ACT: Invoking extract_characters via MCP")
        characters = self.invoke_tool("extract_characters", scene_manifest=manifest)
        self.log(state, f"ACT: Extracted {len(characters)} characters")

        # Commit each character to memory via MCP
        if "commit_memory" in mem_tool_names:
            for char in characters:
                self.log(state, f"ACT: Committing character '{char['name']}' to memory")
                self.registry.invoke(
                    "commit_memory",
                    data_type="character",
                    data_id=f"char_{char['name'].lower().replace(' ', '_')}",
                    content=json.dumps(char),
                    metadata={
                        "name": char["name"],
                        "scenes": str(char.get("scenes_appeared", [])),
                    },
                )

        # ---- 4. UPDATE ----
        character_db = {
            "generated_at": datetime.now().isoformat(),
            "total_characters": len(characters),
            "characters": {
                char["name"]: {
                    "name": char["name"],
                    "personality_traits": char.get("personality_traits", []),
                    "appearance": char.get("appearance", ""),
                    "reference_style": char.get("reference_style", ""),
                    "scenes_appeared": char.get("scenes_appeared", []),
                    "dialogue_count": char.get("dialogue_count", 0),
                }
                for char in characters
            },
        }

        state["characters"] = characters
        state["character_db"] = character_db
        self.log(state, "UPDATE: character_db built and state updated")

        return state
