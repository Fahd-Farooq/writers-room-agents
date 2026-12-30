"""
Human-in-the-Loop (HITL) Agent

Role: Provides a checkpoint control before the pipeline continues.

Why required:
  - Prevents hallucinated scripts from propagating
  - Ensures user intent alignment before character/image generation

Reasoning Loop:
  1. PERCEIVE  — read scene_manifest and validation_result from state
  2. REASON    — present summary to user for review
  3. ACT       — prompt user for approval / rejection
  4. UPDATE    — set hitl_approved flag in state
"""

from __future__ import annotations
import json
from agents.base import BaseAgent


class HITLAgent(BaseAgent):
    name = "hitl"
    capability = None  # No MCP tools needed

    def run(self, state: dict) -> dict:
        # ---- 1. PERCEIVE ----
        manifest = state.get("scene_manifest", {})
        validation = state.get("validation_result", {})
        mode = state.get("mode", "unknown")
        self.log(state, f"PERCEIVE: Mode={mode}, scenes={len(manifest.get('scenes', []))}")

        # ---- 2. REASON ----
        self.log(state, "REASON: Preparing summary for human review")

        print("\n" + "=" * 60)
        print("  HUMAN-IN-THE-LOOP CHECKPOINT")
        print("=" * 60)
        print(f"\n  Mode: {mode}")
        print(f"  Title: {manifest.get('title', 'N/A')}")
        print(f"  Scenes: {len(manifest.get('scenes', []))}")

        if validation and not validation.get("valid", True):
            print(f"\n  [!] Validation warnings:")
            for err in validation.get("errors", []):
                print(f"    - {err}")
            for sug in validation.get("suggestions", []):
                print(f"    -> {sug}")

        print("\n  Scene Summary:")
        for scene in manifest.get("scenes", []):
            print(f"    [{scene.get('scene_number')}] {scene.get('heading', 'N/A')}")
            for d in scene.get("dialogue", [])[:2]:
                print(f"         {d['character']}: \"{d['line'][:60]}...\"")

        print("\n" + "-" * 60)

        # ---- 3. ACT ----
        self.log(state, "ACT: Requesting human approval")
        try:
            choice = input("  Approve and continue? [Y/n]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            choice = "y"  # Default to yes in non-interactive mode

        approved = choice in ("", "y", "yes")

        # ---- 4. UPDATE ----
        state["hitl_approved"] = approved
        if approved:
            self.log(state, "UPDATE: Human APPROVED -- proceeding to character extraction")
            print("  [OK] Approved. Continuing pipeline...\n")
        else:
            self.log(state, "UPDATE: Human REJECTED -- pipeline will halt")
            print("  [X] Rejected. Pipeline will stop.\n")

        return state
