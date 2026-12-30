"""
MCP Tool implementations for The Writer's Room.

Each tool is registered with the MCP registry at startup. Agents discover
and invoke these tools at runtime through the registry — never directly.
"""

from __future__ import annotations
import json
import re
import hashlib
import textwrap
from datetime import datetime

import config
from mcp_tools.registry import MCPRegistry
from memory.vector_store import VectorMemory

# ---------------------------------------------------------------------------
# Lazy-initialised shared memory instance
# ---------------------------------------------------------------------------
_memory: VectorMemory | None = None


def _get_memory() -> VectorMemory:
    global _memory
    if _memory is None:
        _memory = VectorMemory()
    return _memory


# ---------------------------------------------------------------------------
# LLM helper – Ollama (local, free) with template fallback
# ---------------------------------------------------------------------------

def _llm_generate(prompt: str, system: str = "") -> str:
    """Call Ollama for text generation; fall back to template if unavailable."""
    try:
        import ollama as _ollama
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": prompt})
        resp = _ollama.chat(model=config.OLLAMA_MODEL, messages=messages)
        return resp["message"]["content"]
    except Exception:
        return _template_fallback(prompt)


def _template_fallback(prompt: str) -> str:
    """Deterministic template-based script generation when no LLM is available."""
    # Extract a theme/subject from the prompt
    theme = prompt.strip().split("\n")[0][:120]
    return textwrap.dedent(f"""\
        FADE IN:

        EXT. CITY STREET - DAY

        A bustling city street. People hurry past. The camera finds ALEX, mid-20s,
        determined expression, walking against the flow.

                        ALEX
                (to self)
            Today is the day everything changes.

        INT. COFFEE SHOP - DAY

        Alex enters a cozy coffee shop. Behind the counter, MAYA, early 30s,
        warm smile, notices Alex.

                        MAYA
            The usual?

                        ALEX
            Not today. Today I need something stronger.

        Maya raises an eyebrow, intrigued.

                        MAYA
            Sounds like you have a story to tell.

                        ALEX
            More than a story — a plan.

        Alex pulls out a worn notebook and opens it on the counter. Maya leans in.

        EXT. ROOFTOP - SUNSET

        Alex and JORDAN, late 20s, confident and sharp, stand on a rooftop
        overlooking the city skyline.

                        JORDAN
            You really think this can work?

                        ALEX
            I don't think. I know.

        Jordan smiles and extends a hand. Alex shakes it.

                        JORDAN
            Then let's begin.

        FADE OUT.

        (Theme: {theme})
    """)


# ===================================================================
# TOOL: generate_script_segment
# ===================================================================

def _generate_script_segment(prompt: str, num_scenes: int = 3) -> dict:
    """Generate a multi-scene screenplay segment from a prompt."""
    system = (
        "You are a professional screenwriter. Generate a structured screenplay "
        f"with exactly {num_scenes} scenes. Each scene MUST have:\n"
        "- A scene heading (INT./EXT. LOCATION - TIME)\n"
        "- Action/description lines\n"
        "- Dialogue with character names in CAPS\n"
        "- Visual cues in parentheticals or brackets\n"
        "Return ONLY the screenplay text, no commentary."
    )
    raw_script = _llm_generate(prompt, system)

    # Parse into structured scenes
    scenes = _parse_screenplay(raw_script)

    return {
        "raw_script": raw_script,
        "scenes": scenes,
        "num_scenes": len(scenes),
        "generated_at": datetime.now().isoformat(),
    }


def _parse_screenplay(text: str) -> list[dict]:
    """Parse raw screenplay text into structured scene dicts."""
    scene_pattern = re.compile(
        r"((?:INT\.|EXT\.|INT\./EXT\.)\s+.+?)(?=\n(?:INT\.|EXT\.|INT\./EXT\.)|FADE OUT|$)",
        re.DOTALL | re.IGNORECASE,
    )
    matches = scene_pattern.findall(text)

    if not matches:
        # Fallback: split on blank-line clusters
        blocks = re.split(r"\n{3,}", text)
        matches = [b for b in blocks if b.strip()]

    scenes = []
    for idx, block in enumerate(matches, 1):
        lines = block.strip().split("\n")
        heading = lines[0].strip() if lines else f"SCENE {idx}"

        # Extract dialogue
        dialogue = []
        char_pattern = re.compile(r"^\s{10,}([A-Z][A-Z\s]+)$")
        i = 0
        while i < len(lines):
            m = char_pattern.match(lines[i])
            if m:
                character = m.group(1).strip()
                dial_lines = []
                i += 1
                while i < len(lines) and lines[i].strip() and not char_pattern.match(lines[i]):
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

        # Extract action lines (non-heading, non-dialogue)
        action_lines = []
        for line in lines[1:]:
            stripped = line.strip()
            if stripped and not char_pattern.match(line) and not stripped.startswith("("):
                is_dial = any(stripped in d["line"] for d in dialogue)
                if not is_dial:
                    action_lines.append(stripped)

        scenes.append({
            "scene_number": idx,
            "heading": heading,
            "action": " ".join(action_lines[:5]),
            "dialogue": dialogue,
            "visual_cues": _extract_visual_cues(block),
        })

    return scenes


def _extract_visual_cues(text: str) -> list[str]:
    """Pull visual cues from parentheticals and bracketed directives."""
    cues = re.findall(r"\[([^\]]+)\]", text)
    cues += re.findall(r"\(([^)]+)\)", text)
    return cues


# ===================================================================
# TOOL: validate_script
# ===================================================================

def _validate_script(script_text: str) -> dict:
    """Validate a manually-provided screenplay for structural correctness."""
    errors = []
    suggestions = []
    lines = script_text.strip().split("\n")

    # Check 1: scene headings
    heading_pattern = re.compile(r"^(INT\.|EXT\.|INT\./EXT\.)\s+", re.IGNORECASE)
    headings = [l for l in lines if heading_pattern.match(l.strip())]
    if not headings:
        errors.append("No scene headings found (expected INT./EXT. LOCATION - TIME)")
        suggestions.append("Add scene headings like: INT. COFFEE SHOP - DAY")

    # Check 2: dialogue labels (character names in CAPS indented)
    char_pattern = re.compile(r"^\s{4,}([A-Z][A-Z\s]{1,30})$")
    dialogue_labels = [l for l in lines if char_pattern.match(l)]
    if not dialogue_labels:
        errors.append("No dialogue labels found (character names should be in CAPS)")
        suggestions.append("Character names should be centered/indented in ALL CAPS")

    # Check 3: action descriptions
    non_empty = [l.strip() for l in lines if l.strip()]
    action_lines = [
        l for l in non_empty
        if not heading_pattern.match(l)
        and not char_pattern.match("    " + l)
        and not l.startswith("(")
    ]
    if len(action_lines) < 2:
        errors.append("Insufficient action/description lines")
        suggestions.append("Add descriptive action lines between dialogue blocks")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "suggestions": suggestions,
        "stats": {
            "num_scenes": len(headings),
            "num_dialogue_labels": len(dialogue_labels),
            "total_lines": len(non_empty),
        },
    }


# ===================================================================
# TOOL: extract_characters
# ===================================================================

def _extract_characters(scene_manifest: dict) -> list[dict]:
    """Extract unique characters from a scene manifest and build profiles."""
    scenes = scene_manifest.get("scenes", [])
    char_names: dict[str, dict] = {}

    for scene in scenes:
        # From dialogue
        for dial in scene.get("dialogue", []):
            name = dial["character"].strip().upper()
            if name not in char_names:
                char_names[name] = {
                    "name": name.title(),
                    "scenes_appeared": [],
                    "dialogue_count": 0,
                    "raw_lines": [],
                }
            char_names[name]["scenes_appeared"].append(scene.get("scene_number", 0))
            char_names[name]["dialogue_count"] += 1
            char_names[name]["raw_lines"].append(dial["line"])

        # From action text
        action = scene.get("action", "")
        for word in re.findall(r"\b([A-Z]{2,})\b", action):
            if word not in ("INT", "EXT", "DAY", "NIGHT", "THE", "AND", "FADE", "CUT"):
                if word not in char_names:
                    char_names[word] = {
                        "name": word.title(),
                        "scenes_appeared": [scene.get("scene_number", 0)],
                        "dialogue_count": 0,
                        "raw_lines": [],
                    }

    # Build character profiles using LLM or template
    characters = []
    for cname, info in char_names.items():
        lines_sample = " | ".join(info["raw_lines"][:3])
        profile = _build_character_profile(info["name"], lines_sample)
        profile["scenes_appeared"] = sorted(set(info["scenes_appeared"]))
        profile["dialogue_count"] = info["dialogue_count"]
        characters.append(profile)

    return characters


def _build_character_profile(name: str, dialogue_sample: str) -> dict:
    """Generate a character profile with appearance and traits."""
    prompt = (
        f"Character name: {name}\n"
        f"Sample dialogue: {dialogue_sample}\n\n"
        "Based on the name and dialogue, provide a JSON object with:\n"
        '- "name": the character name\n'
        '- "personality_traits": list of 3-4 traits\n'
        '- "appearance": physical description (1-2 sentences)\n'
        '- "reference_style": art/visual style reference\n'
        "Return ONLY valid JSON, no commentary."
    )
    try:
        import ollama as _ollama
        resp = _ollama.chat(
            model=config.OLLAMA_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
        text = resp["message"]["content"]
        # Try to parse JSON from response
        json_match = re.search(r"\{.*\}", text, re.DOTALL)
        if json_match:
            profile = json.loads(json_match.group())
            profile["name"] = name
            return profile
    except Exception:
        pass

    # Template fallback
    return {
        "name": name,
        "personality_traits": _infer_traits(name, dialogue_sample),
        "appearance": _infer_appearance(name),
        "reference_style": "realistic cinematic portrait",
    }


def _infer_traits(name: str, dialogue: str) -> list[str]:
    """Heuristic trait inference from dialogue."""
    traits = ["determined"]
    if "?" in dialogue:
        traits.append("curious")
    if "!" in dialogue:
        traits.append("passionate")
    if len(dialogue) > 100:
        traits.append("talkative")
    else:
        traits.append("reserved")
    return traits


def _infer_appearance(name: str) -> str:
    """Template-based appearance description."""
    # Use name hash for deterministic variety
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)
    ages = ["early 20s", "mid-20s", "late 20s", "early 30s", "mid-30s"]
    builds = ["athletic build", "slim build", "average build", "sturdy build"]
    hair = ["dark hair", "brown hair", "light hair", "auburn hair"]
    age = ages[h % len(ages)]
    build = builds[(h >> 4) % len(builds)]
    hr = hair[(h >> 8) % len(hair)]
    return f"{age}, {build}, {hr}, expressive eyes."


# ===================================================================
# TOOL: generate_character_image
# ===================================================================

# Lazy-loaded Stable Diffusion pipeline (singleton so the model loads once)
_sd_pipe = None
_sd_available: bool | None = None  # None = not checked yet


def _get_sd_pipeline():
    """Load SD Turbo pipeline once, reuse for all characters."""
    global _sd_pipe, _sd_available
    if _sd_available is False:
        return None
    if _sd_pipe is not None:
        return _sd_pipe
    try:
        import torch
        from diffusers import AutoPipelineForText2Image

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        variant = "fp16" if device == "cuda" else None

        print(f"    [SD Turbo] Loading model on {device} ({dtype})... (first time takes a few minutes)")

        load_kwargs = {
            "torch_dtype": dtype,
        }
        if variant:
            load_kwargs["variant"] = variant

        _sd_pipe = AutoPipelineForText2Image.from_pretrained(
            "stabilityai/sd-turbo",
            **load_kwargs,
        )
        _sd_pipe.to(device)
        _sd_available = True
        print(f"    [SD Turbo] Model loaded successfully on {device}")
        return _sd_pipe
    except Exception as e:
        print(f"    [SD Turbo] Not available ({e}), falling back to Pillow cards")
        _sd_available = False
        return None


def _generate_character_image(
    name: str,
    appearance: str,
    traits: list[str],
    output_dir: str,
) -> str:
    """Generate a character reference image. Tries SD Turbo first, falls back to Pillow."""
    import os

    os.makedirs(output_dir, exist_ok=True)
    safe_name = re.sub(r"[^a-zA-Z0-9]", "_", name.lower())
    filepath = os.path.join(output_dir, f"{safe_name}.png")

    # --- Attempt 1: Stable Diffusion Turbo (AI-generated portrait) ---
    pipe = _get_sd_pipeline()
    if pipe is not None:
        try:
            traits_str = ", ".join(traits[:4])
            prompt = (
                f"portrait of {name}, {appearance}, "
                f"personality: {traits_str}, "
                f"cinematic lighting, detailed face, realistic style, "
                f"character concept art, studio portrait"
            )
            print(f"    [SD Turbo] Generating: {prompt[:80]}...")

            result = pipe(
                prompt=prompt,
                num_inference_steps=1,
                guidance_scale=0.0,
                width=512,
                height=512,
            )
            image = result.images[0]
            image.save(filepath)
            return filepath
        except Exception as e:
            print(f"    [SD Turbo] Generation failed ({e}), falling back to Pillow")

    # --- Attempt 2: Pillow character card (always works) ---
    return _generate_pillow_card(name, appearance, traits, output_dir, filepath)


def _generate_pillow_card(
    name: str,
    appearance: str,
    traits: list[str],
    output_dir: str,
    filepath: str,
) -> str:
    """Fallback: draw a styled character reference card with Pillow."""
    from PIL import Image, ImageDraw, ImageFont
    from config import IMAGE_WIDTH, IMAGE_HEIGHT

    width, height = IMAGE_WIDTH, IMAGE_HEIGHT
    h = int(hashlib.md5(name.encode()).hexdigest(), 16)

    bg_colors = [
        (45, 52, 54), (44, 62, 80), (39, 60, 46),
        (74, 35, 90), (100, 30, 22), (20, 50, 72),
    ]
    bg = bg_colors[h % len(bg_colors)]
    accent_colors = [
        (241, 196, 15), (46, 204, 113), (52, 152, 219),
        (231, 76, 60), (155, 89, 182), (230, 126, 34),
    ]
    accent = accent_colors[(h >> 4) % len(accent_colors)]

    img = Image.new("RGB", (width, height), bg)
    draw = ImageDraw.Draw(img)

    try:
        font_large = ImageFont.truetype("arial.ttf", 32)
        font_medium = ImageFont.truetype("arial.ttf", 20)
        font_small = ImageFont.truetype("arial.ttf", 16)
    except (OSError, IOError):
        font_large = ImageFont.load_default()
        font_medium = font_large
        font_small = font_large

    # Header bar
    draw.rectangle([(0, 0), (width, 80)], fill=accent)
    draw.text((20, 20), name.upper(), fill=(255, 255, 255), font=font_large)

    # Character silhouette area
    silhouette_y = 100
    silhouette_h = 300
    draw.rectangle(
        [(width // 4, silhouette_y), (3 * width // 4, silhouette_y + silhouette_h)],
        fill=(max(bg[0] + 20, 0), max(bg[1] + 20, 0), max(bg[2] + 20, 0)),
        outline=accent,
        width=2,
    )
    cx, cy = width // 2, silhouette_y + 70
    draw.ellipse([(cx - 40, cy - 40), (cx + 40, cy + 40)], fill=accent, outline=(255, 255, 255))
    draw.polygon(
        [(cx - 30, cy + 45), (cx + 30, cy + 45),
         (cx + 60, silhouette_y + silhouette_h - 20),
         (cx - 60, silhouette_y + silhouette_h - 20)],
        fill=accent,
    )
    draw.text(
        (cx - 60, silhouette_y + silhouette_h - 15),
        "CHARACTER REFERENCE",
        fill=(200, 200, 200),
        font=font_small,
    )

    # Appearance section
    y = silhouette_y + silhouette_h + 20
    draw.text((20, y), "APPEARANCE", fill=accent, font=font_medium)
    y += 30
    for line in _wrap_text(appearance, 50):
        draw.text((20, y), line, fill=(220, 220, 220), font=font_small)
        y += 22

    # Traits section
    y += 10
    draw.text((20, y), "TRAITS", fill=accent, font=font_medium)
    y += 30
    for trait in traits[:5]:
        draw.text((30, y), f"* {trait}", fill=(200, 200, 200), font=font_small)
        y += 22

    # Footer
    draw.rectangle([(0, height - 40), (width, height)], fill=accent)
    draw.text(
        (20, height - 32),
        "THE WRITER'S ROOM -- Character Sheet",
        fill=(255, 255, 255),
        font=font_small,
    )

    img.save(filepath)
    return filepath


def _wrap_text(text: str, width: int) -> list[str]:
    """Simple word-wrap."""
    words = text.split()
    lines, current = [], ""
    for w in words:
        if len(current) + len(w) + 1 <= width:
            current = f"{current} {w}" if current else w
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines


# ===================================================================
# TOOL: commit_memory
# ===================================================================

def _commit_memory(
    data_type: str,
    data_id: str,
    content: str,
    metadata: dict | None = None,
) -> dict:
    """Persist data to the vector memory store."""
    mem = _get_memory()
    if data_type == "script":
        mem.store_script(data_id, content, metadata)
    elif data_type == "character":
        mem.store_character(data_id, content, metadata)
    elif data_type == "image":
        mem.store_image_ref(data_id, content, metadata)
    else:
        return {"success": False, "error": f"Unknown data_type: {data_type}"}
    return {"success": True, "data_type": data_type, "data_id": data_id}


# ===================================================================
# TOOL: query_memory
# ===================================================================

def _query_memory(data_type: str, query: str, n: int = 3) -> list[dict]:
    """Query the vector memory store."""
    mem = _get_memory()
    if data_type == "script":
        return mem.query_scripts(query, n)
    elif data_type == "character":
        return mem.query_characters(query, n)
    elif data_type == "image":
        return mem.query_images(query, n)
    return []


# ===================================================================
# Registration — called once at startup
# ===================================================================

def register_all_tools():
    """Register every tool with the global MCP registry."""
    registry = MCPRegistry.get_instance()

    registry.register(
        name="generate_script_segment",
        description="Generate a multi-scene screenplay segment from a text prompt.",
        input_schema={
            "properties": {
                "prompt": {"type": "string", "description": "Creative prompt"},
                "num_scenes": {"type": "integer", "description": "Number of scenes", "default": 3},
            },
            "required": ["prompt"],
        },
        handler=_generate_script_segment,
        capabilities=["script", "generation"],
    )

    registry.register(
        name="validate_script",
        description="Validate a manually-provided screenplay for structural correctness.",
        input_schema={
            "properties": {
                "script_text": {"type": "string", "description": "Raw screenplay text"},
            },
            "required": ["script_text"],
        },
        handler=_validate_script,
        capabilities=["script", "validation"],
    )

    registry.register(
        name="extract_characters",
        description="Extract and profile characters from a scene manifest.",
        input_schema={
            "properties": {
                "scene_manifest": {"type": "object", "description": "Scene manifest dict"},
            },
            "required": ["scene_manifest"],
        },
        handler=_extract_characters,
        capabilities=["character"],
    )

    registry.register(
        name="generate_character_image",
        description="Generate a visual reference image for a character.",
        input_schema={
            "properties": {
                "name": {"type": "string"},
                "appearance": {"type": "string"},
                "traits": {"type": "array", "items": {"type": "string"}},
                "output_dir": {"type": "string"},
            },
            "required": ["name", "appearance", "traits", "output_dir"],
        },
        handler=_generate_character_image,
        capabilities=["image", "generation"],
    )

    registry.register(
        name="commit_memory",
        description="Persist data (script, character, image ref) to vector memory.",
        input_schema={
            "properties": {
                "data_type": {"type": "string", "enum": ["script", "character", "image"]},
                "data_id": {"type": "string"},
                "content": {"type": "string"},
                "metadata": {"type": "object"},
            },
            "required": ["data_type", "data_id", "content"],
        },
        handler=_commit_memory,
        capabilities=["memory"],
    )

    registry.register(
        name="query_memory",
        description="Query the vector memory store for past data.",
        input_schema={
            "properties": {
                "data_type": {"type": "string", "enum": ["script", "character", "image"]},
                "query": {"type": "string"},
                "n": {"type": "integer", "default": 3},
            },
            "required": ["data_type", "query"],
        },
        handler=_query_memory,
        capabilities=["memory"],
    )

    return registry
