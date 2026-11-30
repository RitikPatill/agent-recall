# agent-recall

> Persistent, semantically searchable memory for LLM agents — zero infrastructure, one file on disk.

---

## Problem

Most LLM agent demos lose all context when the process exits. Full vector databases (Pinecone, Weaviate) solve this but require external infrastructure, accounts, and ongoing cost. Agent Recall fills the gap: it is the **SQLite of agent memory** — a local file, one `pip install`, no servers.

```
 Agent Loop
 ──────────
 User message
      │
      ▼
 recall.search(msg)        ← retrieve top-k relevant memories
      │
      ▼
 Inject into system prompt
      │
      ▼
 LLM call (Claude / GPT)
      │
      ▼
 recall.store(response)    ← persist assistant reply
      │
      ▼
 Return to user
```

Memories survive process restarts and are queryable in milliseconds using cosine similarity over locally stored embeddings.

---

## What works (M1 + M2 + M3 + M4 + M5)

The package is installable via `pip install -e ".[dev]"` and the core memory operations are fully functional.

**M1 — Scaffold**

- **Package layout** — `src/agent_recall/` with modules for every planned component: `core`, `db`, `embeddings`, `cli`, `server`.
- **`pyproject.toml`** — `hatchling` build, Python >= 3.10, all runtime and dev dependencies pinned (`fastapi`, `uvicorn`, `click`, `openai`, `scikit-learn`, `numpy`, `pydantic`; dev extras: `pytest`, `ruff`, `mypy`, `httpx`).
- **`recall` entry point** — registered as `recall = agent_recall.cli:cli`; the Click app is stubbed pending M3.
- **Tooling** — `ruff` (line-length 88, py310) and `mypy` (strict) configured in `pyproject.toml`.

**M2 — Core storage layer**

- **SQLite schema** — `memories` table with columns `id` (UUID), `text`, `embedding` (BLOB), `metadata` (JSON), and `created_at`. Database file is created automatically on first use.
- **`embed()`** — dual-backend embedding helper: `text-embedding-3-small` via the OpenAI API when `OPENAI_API_KEY` is set; offline scikit-learn TF-IDF fallback when it is not.
- **`store(text, metadata)`** — embeds and persists a memory; returns the assigned UUID.
- **`search(query, top_k)`** — embeds the query, loads all stored vectors into NumPy, ranks by cosine similarity, and returns the top-k results with scores.
- **`forget(memory_id)`** — hard-deletes a single memory by UUID.
- **`wipe()`** — clears all memories from the database.
- **Unit tests** — `tests/test_core.py` covers all four public functions using the offline TF-IDF backend (no API key required).

**M3 — Click CLI**

- **`recall store <text> [--tag KEY=VALUE]`** — embeds and stores a snippet; prints the assigned UUID. Tags are repeatable `key=value` pairs stored as metadata.
- **`recall search <query> [--top-k N]`** — semantic search; results rendered as a `rich` table with rank, ID, score, text, and tags columns.
- **`recall list [--limit N]`** — lists stored memories most-recent-first as a `rich` table.
- **`recall forget <id>`** — hard-deletes a memory by UUID with a confirmation echo.
- **`recall wipe --confirm`** — wipes all memories; `--confirm` flag is required (Click rejects the command without it).
- **`rich`** added as a pinned runtime dependency (`>=13.7.0`).
- **CLI tests** — `tests/test_cli.py` covers all five commands using `click.testing.CliRunner` with the offline TF-IDF backend.

**M4 — FastAPI REST server**

- **FastAPI app** — `server.py` implements all four core operations as REST endpoints with Pydantic request/response models.
- **`GET /health`** — returns `{"status": "ok", "version": "..."}`.
- **`POST /store`** — accepts `{"text": "...", "metadata": {...}}`, returns `{"id": "..."}`.
- **`GET /search?q=...&k=5`** — returns ranked results with `id`, `text`, `metadata`, `score`; 422 if `q` is absent.
- **`DELETE /forget/{id}`** — idempotent hard-delete; always 200.
- **`DELETE /wipe`** — wipes all memories; returns `{"deleted": <count>}`.
- **`recall serve`** — CLI command to start the server via uvicorn (`--host`, `--port`, `--reload`).
- **REST tests** — `tests/test_server.py` covers all endpoints using `httpx.AsyncClient` with ASGI transport (no live server needed).
- **`examples/api.sh`** — curl cheatsheet for every endpoint.

**M5 — Claude agent example**

- **`examples/agent_loop.py`** — a ~80-line self-contained REPL demonstrating the full recall loop with Claude (`claude-sonnet-4-6`).
  - **RECALL POINT 1**: `recall.search(user_input, top_k=3)` retrieves relevant memories before each LLM call.
  - **RECALL POINT 2**: top memories are injected as a numbered list in the system prompt; Claude streams the reply.
  - **RECALL POINT 3**: `recall.store(full_reply, metadata={"role": "assistant"})` persists the assistant response (not the user message); the role tag keeps retrieval clean and enables downstream filtering.
- Memories survive process restarts — context accumulates across sessions automatically.
- Requires `ANTHROPIC_API_KEY`; optionally `OPENAI_API_KEY` for richer embeddings (falls back to TF-IDF).
- `anthropic>=0.28.0` added as a runtime dependency.

---

## Agent Loop Example

```bash
export ANTHROPIC_API_KEY=sk-ant-...
python examples/agent_loop.py
```

```
Agent Recall REPL  (type 'quit' or 'exit' to stop)

You: My favourite language is Python
Assistant: Great choice! Python is known for its readability and versatility...

You: What's my favourite language?
Assistant: Based on our previous conversation, your favourite language is Python!
```

The agent injects the top-3 most relevant past memories into every system prompt, so Claude always has context from previous sessions.

---

## API

```python
import agent_recall as recall

# Store a memory
memory_id = recall.store("User prefers dark mode", metadata={"session": "abc"})

# Retrieve relevant memories
results = recall.search("What are the user's UI preferences?", top_k=3)
# [{"id": "...", "text": "User prefers dark mode", "metadata": {...}, "score": 0.92}]

# Delete a specific memory
recall.forget(memory_id)

# Wipe everything
recall.wipe()
```

---

## CLI

Install the package and use the `recall` command:

```bash
# Store a snippet (optional metadata tags)
recall store "User is based in Berlin"
recall store "User prefers dark mode" --tag source=chat --tag session=abc

# Semantic search
recall search "where does the user live?" --top-k 5

# List all memories (most recent first)
recall list --limit 20

# Delete a specific memory by ID
recall forget <memory-id>

# Wipe ALL memories (--confirm required)
recall wipe --confirm
```

Results for `search` and `list` are rendered as formatted tables using `rich`.

---

## REST API

| Method   | Endpoint             | Description                    |
|----------|----------------------|--------------------------------|
| `GET`    | `/health`            | Server health and version      |
| `POST`   | `/store`             | Embed and store a memory       |
| `GET`    | `/search?q=...&k=5`  | Semantic search over memories  |
| `DELETE` | `/forget/{id}`       | Hard-delete a memory by ID     |
| `DELETE` | `/wipe`              | Clear all memories             |

Start the server:

```bash
recall serve --port 8000
# or
uvicorn agent_recall.server:app --reload
```

Example requests (see `examples/api.sh` for the full cheatsheet):

```bash
# Health
curl http://localhost:8000/health

# Store
curl -X POST http://localhost:8000/store \
  -H "Content-Type: application/json" \
  -d '{"text": "The sky is blue", "metadata": {"source": "observation"}}'

# Search
curl "http://localhost:8000/search?q=sky&k=3"

# Forget
curl -X DELETE http://localhost:8000/forget/<memory-id>

# Wipe all
curl -X DELETE http://localhost:8000/wipe
```

---

## Architecture

```
src/agent_recall/
├── __init__.py      # package version + public re-exports
├── core.py          # public API: store, search, forget, wipe
├── db.py            # SQLite persistence layer
├── embeddings.py    # OpenAI + offline TF-IDF backends
├── cli.py           # Click CLI                         (M3)
└── server.py        # FastAPI REST server               (M4)

tests/
├── test_placeholder.py   # version smoke test
├── test_core.py          # unit tests for M2 (offline TF-IDF backend)
├── test_cli.py           # CLI tests for M3 (CliRunner, offline TF-IDF)
└── test_server.py        # REST server tests for M4 (httpx ASGI transport)

examples/
├── api.sh                # curl cheatsheet for every REST endpoint (M4)
└── agent_loop.py         # interactive REPL with full recall loop   (M5)
```

Storage: a single `memories.db` SQLite file in the working directory. Each row holds the raw text, a JSON blob for optional metadata, and the embedding vector serialised as a binary blob. At query time, all vectors are loaded into NumPy and ranked by cosine similarity; no approximate-nearest-neighbour index is required at the scale this library targets.

**Embedding backends:**
- `openai` — `text-embedding-3-small` via the OpenAI API; requires `OPENAI_API_KEY`.
- `tfidf` — offline scikit-learn TF-IDF; no API key required; suitable for CI and local demos.

---

## Installation

Once published:

```bash
pip install agent-recall
```

For development (current):

```bash
pip install -e ".[dev]"
```

**Embedding backends:**
- **OpenAI** (`text-embedding-3-small`): set `OPENAI_API_KEY` in your environment.
- **Offline TF-IDF**: works with no API key — useful for CI and local demos.

---

## Status

| Milestone | Description                              | Status  |
|-----------|------------------------------------------|---------|
| M1        | Scaffold + README                        | Done    |
| M2        | SQLite storage + embedding backends      | Done    |
| M3        | Click CLI                                | Done    |
| M4        | FastAPI REST server                      | Done    |
| M5        | Claude agent example                     | Done    |
| M6        | Benchmarks + packaging                   | Planned |

---

## License

MIT © 2024 Ritik
