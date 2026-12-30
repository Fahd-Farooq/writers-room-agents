#!/usr/bin/env python3
"""
The Writer's Room — Autonomous Story and Image Generation Layer
Phase 1 of PROJECT MONTAGE

Entry point for the multi-agent pipeline.

Usage:
    # Autonomous mode (provide a prompt):
    python main.py --prompt "A story about two friends starting a tech company"

    # Manual mode (provide a script file):
    python main.py --script path/to/screenplay.txt

    # Interactive mode:
    python main.py
"""

from __future__ import annotations
import argparse
import json
import os
import sys

# Ensure project root is on the path
sys.path.insert(0, os.path.dirname(__file__))

import config
from mcp_tools.tools import register_all_tools
from mcp_tools.registry import MCPRegistry
from workflow import compile_workflow


def save_outputs(final_state: dict):
    """Write scene_manifest.json, character_db.json, and report image paths."""
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    os.makedirs(config.IMAGE_ASSETS_DIR, exist_ok=True)

    # scene_manifest.json
    manifest = final_state.get("scene_manifest", {})
    with open(config.SCENE_MANIFEST_PATH, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Saved: {config.SCENE_MANIFEST_PATH}")

    # character_db.json
    char_db = final_state.get("character_db", {})
    with open(config.CHARACTER_DB_PATH, "w", encoding="utf-8") as f:
        json.dump(char_db, f, indent=2, ensure_ascii=False)
    print(f"  [OK] Saved: {config.CHARACTER_DB_PATH}")

    # Image paths
    image_paths = final_state.get("image_paths", [])
    for p in image_paths:
        print(f"  [OK] Image: {p}")


def print_summary(final_state: dict):
    """Print a summary of the pipeline run."""
    print("\n" + "=" * 60)
    print("  PIPELINE COMPLETE")
    print("=" * 60)

    manifest = final_state.get("scene_manifest", {})
    print(f"\n  Title: {manifest.get('title', 'N/A')}")
    print(f"  Mode: {final_state.get('mode', 'N/A')}")
    print(f"  Scenes: {len(manifest.get('scenes', []))}")

    char_db = final_state.get("character_db", {})
    print(f"  Characters: {char_db.get('total_characters', 0)}")
    print(f"  Images: {len(final_state.get('image_paths', []))}")
    print(f"  Memory committed: {final_state.get('memory_committed', False)}")

    if final_state.get("errors"):
        print(f"\n  Errors:")
        for e in final_state["errors"]:
            print(f"    - {e}")

    print("\n  Agent Trace:")
    for msg in final_state.get("messages", []):
        print(f"    {msg}")

    print()


def run_pipeline(user_input: str, mode: str = ""):
    """Execute the full Writer's Room pipeline."""
    # Step 1: Register all MCP tools
    print("\n[1/2] Registering MCP tools...")
    registry = register_all_tools()
    tools = registry.list_tools()
    print(f"  Registered {len(tools)} tools: {[t['name'] for t in tools]}")

    # Step 2: Compile and run the LangGraph workflow
    print("[2/2] Running LangGraph workflow...\n")
    app = compile_workflow()

    initial_state = {
        "mode": mode,
        "user_input": user_input,
        "raw_script": "",
        "scene_manifest": {},
        "validation_result": {},
        "characters": [],
        "character_db": {},
        "image_paths": [],
        "hitl_approved": False,
        "memory_committed": False,
        "messages": [],
        "errors": [],
    }

    # Run the workflow
    final_state = app.invoke(initial_state)

    # Save outputs
    if final_state.get("hitl_approved"):
        save_outputs(final_state)

    # Print summary
    print_summary(final_state)

    return final_state


def interactive_mode():
    """Interactive CLI for choosing mode and providing input."""
    print("\n" + "=" * 60)
    print("  THE WRITER'S ROOM")
    print("  Autonomous Story & Image Generation")
    print("=" * 60)

    print("\n  Choose mode:")
    print("    1) Autonomous — provide a prompt, AI generates the script")
    print("    2) Manual     — paste/type a screenplay for validation")

    try:
        choice = input("\n  Enter choice [1/2]: ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\n  Goodbye!")
        return

    if choice == "2":
        mode = "manual"
        print("\n  Paste your screenplay below (enter a blank line when done):")
        lines = []
        try:
            while True:
                line = input()
                if line == "":
                    if lines and lines[-1] == "":
                        break  # Double blank line = done
                lines.append(line)
        except (EOFError, KeyboardInterrupt):
            pass
        user_input = "\n".join(lines)
    else:
        mode = "autonomous"
        try:
            user_input = input("\n  Enter your story prompt: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n  Goodbye!")
            return

    if not user_input:
        print("  No input provided. Exiting.")
        return

    run_pipeline(user_input, mode)


def main():
    parser = argparse.ArgumentParser(
        description="The Writer's Room — Autonomous Story & Image Generation"
    )
    parser.add_argument("--prompt", type=str, help="Story prompt (autonomous mode)")
    parser.add_argument("--script", type=str, help="Path to screenplay file (manual mode)")
    parser.add_argument("--auto-approve", action="store_true",
                        help="Skip human-in-the-loop approval")
    args = parser.parse_args()

    if args.prompt:
        run_pipeline(args.prompt, mode="autonomous")
    elif args.script:
        if not os.path.isfile(args.script):
            print(f"Error: File not found: {args.script}")
            sys.exit(1)
        with open(args.script, "r", encoding="utf-8") as f:
            script_text = f.read()
        run_pipeline(script_text, mode="manual")
    else:
        interactive_mode()


if __name__ == "__main__":
    main()
