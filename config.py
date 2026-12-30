"""Configuration for The Writer's Room system."""

import os

# --- LLM Configuration ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")

# --- Output Paths ---
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
SCENE_MANIFEST_PATH = os.path.join(OUTPUT_DIR, "scene_manifest.json")
CHARACTER_DB_PATH = os.path.join(OUTPUT_DIR, "character_db.json")
IMAGE_ASSETS_DIR = os.path.join(OUTPUT_DIR, "image_assets")

# --- Memory / Vector Store ---
CHROMA_PERSIST_DIR = os.path.join(os.path.dirname(__file__), ".chromadb")
COLLECTION_SCRIPTS = "script_history"
COLLECTION_CHARACTERS = "character_metadata"
COLLECTION_IMAGES = "image_references"

# --- Image Generation ---
IMAGE_WIDTH = 512
IMAGE_HEIGHT = 768
