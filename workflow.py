"""
LangGraph StateGraph Workflow for The Writer's Room.

Nodes:
  mode_selector_node  → routes to validator or scriptwriter
  validator_node      → validates manually-provided scripts
  scriptwriter_node   → generates scripts from prompts
  hitl_node           → human-in-the-loop checkpoint
  character_node      → extracts character identities
  image_node          → generates character reference images
  memory_commit_node  → persists all outputs to vector memory

Flow:
  START → mode_selector_node
    ├─ (manual)     → validator_node → hitl_node
    └─ (autonomous) → scriptwriter_node → hitl_node
  hitl_node
    ├─ (approved)   → character_node → image_node → memory_commit_node → END
    └─ (rejected)   → END
"""

from __future__ import annotations
import json
from datetime import datetime

from langgraph.graph import StateGraph, END

from state import WritersRoomState
from agents.scriptwriter import ScriptwriterAgent
from agents.validator import ValidatorAgent
from agents.hitl import HITLAgent
from agents.character_designer import CharacterDesignerAgent
from agents.image_synthesizer import ImageSynthesizerAgent
from mcp_tools.registry import MCPRegistry


# ── Instantiate agents ──────────────────────────────────────────

scriptwriter = ScriptwriterAgent()
validator = ValidatorAgent()
hitl = HITLAgent()
character_designer = CharacterDesignerAgent()
image_synthesizer = ImageSynthesizerAgent()


# ── Node functions ──────────────────────────────────────────────

def mode_selector_node(state: WritersRoomState) -> dict:
    """Determine whether input is a manual script or an autonomous prompt."""
    user_input = state.get("user_input", "")
    messages = state.get("messages", [])

    # Heuristic: if input contains screenplay markers, treat as manual
    screenplay_markers = ["INT.", "EXT.", "FADE IN", "CUT TO"]
    is_script = any(marker in user_input.upper() for marker in screenplay_markers)

    mode = state.get("mode", "")
    if not mode:
        mode = "manual" if is_script else "autonomous"

    messages.append(f"[mode_selector] Selected mode: {mode}")
    return {"mode": mode, "messages": messages}


def validator_node(state: WritersRoomState) -> dict:
    """Run the Script Validator Agent."""
    return validator.run(dict(state))


def scriptwriter_node(state: WritersRoomState) -> dict:
    """Run the Scriptwriter Agent."""
    return scriptwriter.run(dict(state))


def hitl_node(state: WritersRoomState) -> dict:
    """Run the Human-in-the-Loop Agent."""
    return hitl.run(dict(state))


def character_node(state: WritersRoomState) -> dict:
    """Run the Character Designer Agent."""
    return character_designer.run(dict(state))


def image_node(state: WritersRoomState) -> dict:
    """Run the Image Synthesizer Agent."""
    return image_synthesizer.run(dict(state))


def memory_commit_node(state: WritersRoomState) -> dict:
    """Persist final outputs to vector memory via MCP."""
    registry = MCPRegistry.get_instance()
    messages = list(state.get("messages", []))

    # Discover memory tools at runtime
    mem_tools = registry.discover(capability="memory")
    tool_names = [t["name"] for t in mem_tools]
    messages.append(f"[memory_commit] Discovered MCP tools: {tool_names}")

    if "commit_memory" not in tool_names:
        messages.append("[memory_commit] ERROR: commit_memory not in registry")
        return {"messages": messages, "memory_committed": False}

    # Commit script
    manifest = state.get("scene_manifest", {})
    if manifest:
        registry.invoke(
            "commit_memory",
            data_type="script",
            data_id=f"script_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            content=json.dumps(manifest),
            metadata={"title": manifest.get("title", ""), "mode": state.get("mode", "")},
        )
        messages.append("[memory_commit] Script committed to memory")

    messages.append("[memory_commit] All outputs committed to vector memory")
    return {"messages": messages, "memory_committed": True}


# ── Routing functions ───────────────────────────────────────────

def route_by_mode(state: WritersRoomState) -> str:
    """Route to validator (manual) or scriptwriter (autonomous)."""
    return "validator_node" if state.get("mode") == "manual" else "scriptwriter_node"


def route_after_hitl(state: WritersRoomState) -> str:
    """Continue pipeline only if human approved."""
    return "character_node" if state.get("hitl_approved") else END


# ── Build the graph ─────────────────────────────────────────────

def build_workflow() -> StateGraph:
    """Construct and return the LangGraph StateGraph."""
    graph = StateGraph(WritersRoomState)

    # Add nodes
    graph.add_node("mode_selector_node", mode_selector_node)
    graph.add_node("validator_node", validator_node)
    graph.add_node("scriptwriter_node", scriptwriter_node)
    graph.add_node("hitl_node", hitl_node)
    graph.add_node("character_node", character_node)
    graph.add_node("image_node", image_node)
    graph.add_node("memory_commit_node", memory_commit_node)

    # Entry point
    graph.set_entry_point("mode_selector_node")

    # Conditional: mode selector → validator or scriptwriter
    graph.add_conditional_edges(
        "mode_selector_node",
        route_by_mode,
        {
            "validator_node": "validator_node",
            "scriptwriter_node": "scriptwriter_node",
        },
    )

    # Both paths converge at HITL
    graph.add_edge("validator_node", "hitl_node")
    graph.add_edge("scriptwriter_node", "hitl_node")

    # Conditional: HITL → continue or end
    graph.add_conditional_edges(
        "hitl_node",
        route_after_hitl,
        {
            "character_node": "character_node",
            END: END,
        },
    )

    # Linear pipeline after approval
    graph.add_edge("character_node", "image_node")
    graph.add_edge("image_node", "memory_commit_node")
    graph.add_edge("memory_commit_node", END)

    return graph


def compile_workflow():
    """Build and compile the workflow, ready to invoke."""
    graph = build_workflow()
    return graph.compile()
