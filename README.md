# Writer's Room Agents

A multi-agent pipeline that turns a one-line story prompt into a short structured screenplay, a set of character profiles and a reference image for each character. Everything runs locally, with no API keys.

Built with coding agents as a university project for an Agentic AI course (FAST NUCES, April 2026).

## How it works

```
prompt ──> scriptwriter ──┐
                          ├──> human approval ──> character designer ──> image synthesizer ──> memory
script ──> validator ─────┘          │
                                     └── rejected: stop
```

| Agent | Job |
|---|---|
| Scriptwriter | Turns a prompt into a 3-scene screenplay |
| Validator | Checks a screenplay you supply for scene headings, dialogue labels and action lines |
| Human in the loop | Shows a summary and waits for a yes or no before anything else runs |
| Character designer | Pulls the characters out of the script and builds a profile for each |
| Image synthesizer | Makes a reference image per character |

LangGraph handles the routing and shared state. Agents look up their tools at runtime in a small in-process registry (`mcp_tools/registry.py`). It borrows the tool schema format from MCP, but it isn't an MCP server. Scripts, characters and image references are saved to ChromaDB.

Each model has a fallback, so the pipeline still finishes without it:

- **Text:** Ollama (`gemma3:4b` by default), or a fixed template script
- **Images:** Stable Diffusion Turbo, or a character card drawn with Pillow

## Run it

Python 3.10+.

```bash
python -m venv venv
venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python main.py --prompt "Two friends find a hidden door in their university library"
python main.py --script my_screenplay.txt
```

Optional, for generated text and images:

```bash
ollama pull gemma3:4b
pip install torch
```

On Windows, run `set PYTHONUTF8=1` first if you hit encoding errors.

Results go to `outputs/`: `scene_manifest.json`, `character_db.json` and `image_assets/`.

## Known issues

- Dialogue is matched on indentation. Models often return character names unindented, and those lines end up under `action` with `dialogue` left empty.
- Any all-caps word in an action line can be picked up as a character. One run gave me a character called "Sound".
- `--auto-approve` is accepted but not wired up yet.
- With no input available, the approval step defaults to yes. It should default to no.
- There are no automated tests yet.
