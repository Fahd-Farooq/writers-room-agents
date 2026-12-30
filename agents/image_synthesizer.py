"""
Image Synthesizer Agent

Role: Generates visual representations (reference images) for characters.

Implementation:
  - Uses Pillow-based character card generation (local, no API keys)
  - Accessed via MCP tool: generate_character_image

Output:
  - Character reference images saved to image_assets/

Reasoning Loop:
  1. PERCEIVE  — read characters from state
  2. REASON    — discover image generation tools via MCP
  3. ACT       — invoke generate_character_image for each character
  4. UPDATE    — write image_paths to state, commit refs to memory
"""

from __future__ import annotations
import json
from agents.base import BaseAgent
import config


class ImageSynthesizerAgent(BaseAgent):
    name = "image_synthesizer"
    capability = "image"

    def run(self, state: dict) -> dict:
        # ---- 1. PERCEIVE ----
        characters = state.get("characters", [])
        self.log(state, f"PERCEIVE: {len(characters)} characters to generate images for")

        if not characters:
            self.log(state, "PERCEIVE: No characters found — skipping image generation")
            state["image_paths"] = []
            return state

        # ---- 2. REASON ----
        available_tools = self.discover_tools()
        tool_names = [t["name"] for t in available_tools]
        self.log(state, f"REASON: Discovered MCP tools: {tool_names}")

        memory_tools = self.registry.discover(capability="memory")
        mem_tool_names = [t["name"] for t in memory_tools]

        if "generate_character_image" not in tool_names:
            self.log_error(state, "generate_character_image not found in MCP registry")
            return state

        # ---- 3. ACT ----
        image_paths = []
        for char in characters:
            name = char.get("name", "Unknown")
            appearance = char.get("appearance", "No description available")
            traits = char.get("personality_traits", [])

            self.log(state, f"ACT: Generating image for '{name}' via MCP")
            path = self.invoke_tool(
                "generate_character_image",
                name=name,
                appearance=appearance,
                traits=traits,
                output_dir=config.IMAGE_ASSETS_DIR,
            )
            image_paths.append(path)
            self.log(state, f"ACT: Saved image to {path}")

            # Commit image reference to memory
            if "commit_memory" in mem_tool_names:
                self.registry.invoke(
                    "commit_memory",
                    data_type="image",
                    data_id=f"img_{name.lower().replace(' ', '_')}",
                    content=f"Character image for {name}: {appearance}",
                    metadata={"name": name, "path": path},
                )

        # ---- 4. UPDATE ----
        state["image_paths"] = image_paths
        self.log(state, f"UPDATE: Generated {len(image_paths)} character images")

        return state
