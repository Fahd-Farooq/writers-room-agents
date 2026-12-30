"""
Persistent vector memory layer using ChromaDB.

Stores script history, character metadata, and image references.
Supports agent continuity, failure recovery, and future personalization.
"""

from __future__ import annotations
import json
import chromadb
from chromadb.config import Settings

import config


class VectorMemory:
    """ChromaDB-backed persistent memory for the Writer's Room agents."""

    def __init__(self, persist_dir: str | None = None):
        self._client = chromadb.Client(Settings(
            persist_directory=persist_dir or config.CHROMA_PERSIST_DIR,
            anonymized_telemetry=False,
            is_persistent=True,
        ))
        # Create / get collections
        self.scripts = self._client.get_or_create_collection(
            name=config.COLLECTION_SCRIPTS
        )
        self.characters = self._client.get_or_create_collection(
            name=config.COLLECTION_CHARACTERS
        )
        self.images = self._client.get_or_create_collection(
            name=config.COLLECTION_IMAGES
        )

    # --- Script memory ---

    def store_script(self, script_id: str, text: str, metadata: dict | None = None):
        self.scripts.upsert(
            ids=[script_id],
            documents=[text],
            metadatas=[metadata or {}],
        )

    def query_scripts(self, query: str, n: int = 3) -> list[dict]:
        results = self.scripts.query(query_texts=[query], n_results=n)
        return self._format_results(results)

    # --- Character memory ---

    def store_character(self, char_id: str, description: str, metadata: dict | None = None):
        self.characters.upsert(
            ids=[char_id],
            documents=[description],
            metadatas=[metadata or {}],
        )

    def query_characters(self, query: str, n: int = 5) -> list[dict]:
        results = self.characters.query(query_texts=[query], n_results=n)
        return self._format_results(results)

    # --- Image memory ---

    def store_image_ref(self, image_id: str, description: str, metadata: dict | None = None):
        self.images.upsert(
            ids=[image_id],
            documents=[description],
            metadatas=[metadata or {}],
        )

    def query_images(self, query: str, n: int = 5) -> list[dict]:
        results = self.images.query(query_texts=[query], n_results=n)
        return self._format_results(results)

    # --- Helpers ---

    @staticmethod
    def _format_results(results: dict) -> list[dict]:
        formatted = []
        ids = results.get("ids", [[]])[0]
        docs = results.get("documents", [[]])[0]
        metas = results.get("metadatas", [[]])[0]
        for i, doc_id in enumerate(ids):
            formatted.append({
                "id": doc_id,
                "document": docs[i] if i < len(docs) else "",
                "metadata": metas[i] if i < len(metas) else {},
            })
        return formatted
