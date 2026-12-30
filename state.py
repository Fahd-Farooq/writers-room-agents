"""LangGraph shared state definition for The Writer's Room."""

from typing import TypedDict, Any


class WritersRoomState(TypedDict):
    """Shared state passed between all agents in the LangGraph workflow."""

    # Input
    mode: str                    # "manual" or "autonomous"
    user_input: str              # raw prompt or uploaded script text

    # Script pipeline
    raw_script: str              # raw screenplay text (from user or generated)
    scene_manifest: dict         # structured scene_manifest.json content
    validation_result: dict      # {valid: bool, errors: [], suggestions: []}

    # Character pipeline
    characters: list             # list of extracted character dicts
    character_db: dict           # full character_db.json content

    # Image pipeline
    image_paths: list            # paths to generated images

    # Control flow
    hitl_approved: bool          # human-in-the-loop approval flag
    memory_committed: bool       # whether memory has been persisted

    # Logging
    messages: list               # agent reasoning trace / log messages
    errors: list                 # error messages
