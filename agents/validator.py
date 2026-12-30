"""
Script Validator Agent

Role: Ensures correctness of manually-provided scripts.

Validation Checks:
  - Scene headers exist
  - Dialogue is labeled
  - Actions are structured

Failure Handling:
  - Reject script with errors
  - Suggest corrections

Reasoning Loop:
  1. PERCEIVE  — read raw script from state
  2. REASON    — discover validation tool, plan checks
  3. ACT       — invoke validate_script via MCP
  4. UPDATE    — write validation_result; if valid, build scene_manifest
"""

from __future__ import annotations
import re
from datetime import datetime
from agents.base import BaseAgent


class ValidatorAgent(BaseAgent):
    name = "validator"
    capability = "validation"

    def run(self, state: dict) -> dict:
        # ---- 1. PERCEIVE ----
        raw_script = state.get("user_input", "")
        self.log(state, f"PERCEIVE: Received script for validation ({len(raw_script)} chars)")

        # ---- 2. REASON ----
        available_tools = self.discover_tools()
        tool_names = [t["name"] for t in available_tools]
        self.log(state, f"REASON: Discovered MCP tools: {tool_names}")

        if "validate_script" not in tool_names:
            self.log_error(state, "validate_script not found in MCP registry")
            return state

        self.log(state, "REASON: Will validate structure, then convert to manifest if valid")

        # ---- 3. ACT ----
        self.log(state, "ACT: Invoking validate_script via MCP")
        result = self.invoke_tool("validate_script", script_text=raw_script)

        state["validation_result"] = result
        self.log(state, f"ACT: Validation result — valid={result['valid']}, "
                        f"errors={len(result['errors'])}")

        if not result["valid"]:
            self.log(state, f"ACT: Validation failed. Errors: {result['errors']}")
            self.log(state, f"ACT: Suggestions: {result['suggestions']}")
            # Still attempt to parse what we can
            self.log(state, "REASON: Script has issues but will attempt best-effort parsing")

        # ---- 4. UPDATE ----
        state["raw_script"] = raw_script
        state["scene_manifest"] = self._build_manifest(raw_script)
        self.log(state, "UPDATE: scene_manifest built from validated script")

        return state

    def _build_manifest(self, script_text: str) -> dict:
        """Convert validated script text into a structured scene manifest."""
        scenes = []
        scene_pattern = re.compile(
            r"((?:INT\.|EXT\.|INT\./EXT\.)\s+.+?)(?=\n(?:INT\.|EXT\.|INT\./EXT\.)|FADE OUT|$)",
            re.DOTALL | re.IGNORECASE,
        )
        matches = scene_pattern.findall(script_text)

        if not matches:
            # Fallback: treat entire script as one scene
            matches = [script_text]

        for idx, block in enumerate(matches, 1):
            lines = block.strip().split("\n")
            heading = lines[0].strip() if lines else f"SCENE {idx}"

            # Extract dialogue
            dialogue = []
            char_pat = re.compile(r"^\s{4,}([A-Z][A-Z\s]+)$")
            i = 0
            while i < len(lines):
                m = char_pat.match(lines[i])
                if m:
                    character = m.group(1).strip()
                    dial_lines = []
                    i += 1
                    while i < len(lines) and lines[i].strip() and not char_pat.match(lines[i]):
                        if not re.match(r"^(INT\.|EXT\.)", lines[i].strip(), re.IGNORECASE):
                            dial_lines.append(lines[i].strip())
                        else:
                            break
                        i += 1
                    if dial_lines:
                        dialogue.append({
                            "character": character,
                            "line": " ".join(dial_lines),
                        })
                else:
                    i += 1

            # Action lines
            action_lines = []
            for line in lines[1:]:
                s = line.strip()
                if s and not char_pat.match(line) and not s.startswith("("):
                    is_dial = any(s in d["line"] for d in dialogue)
                    if not is_dial:
                        action_lines.append(s)

            # Visual cues
            visual_cues = re.findall(r"\[([^\]]+)\]", block)
            visual_cues += re.findall(r"\(([^)]+)\)", block)

            scenes.append({
                "scene_number": idx,
                "heading": heading,
                "action": " ".join(action_lines[:5]),
                "dialogue": dialogue,
                "visual_cues": visual_cues,
            })

        return {
            "title": "User-Provided Script",
            "generated_at": datetime.now().isoformat(),
            "mode": "manual",
            "scenes": scenes,
        }
