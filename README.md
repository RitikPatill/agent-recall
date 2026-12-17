# Agent Recall – Persistent Semantic Memory for LLM Agents


> **Video walkthrough:** https://youtu.be/IG8WXs7xI-c
> **60-second overview:** https://youtu.be/7A20R_zb2Dw

> Drop-in persistent memory for LLM agents: embed, store, and semantically retrieve past context across sessions via SQLite.

<!-- TODO: replace with a 5-10 second demo gif. Record with ScreenToGif on
     Windows or peek on macOS. Save to docs/demo.gif and update path here. -->
![demo](docs/demo.gif)

## What it is

Agent Recall is a lightweight Python library, CLI, and REST server that gives LLM agents persistent, semantically searchable memory across sessions. When a process exits, most agent frameworks discard all context. Agent Recall solves this by storing every observation, tool result, or conversation snippet as an embedding in a local SQLite file — queryable in milliseconds at the start of every new session.

It sits in the gap between in-memory lists (which die on restart) and full vector databases (which require external infrastructure). Think of it as the SQLite of agent memory: one `pip install`, one file on disk, no servers.

## Quickstart

```bash
git clone https://github.com/RitikPatill/agent-recall.git
cd agent-recall
pip install -e ".[dev]"

# Store and search memories immediately (no API key needed — uses offline TF-IDF)
recall store "The user's favourite language is Python"
recall store "The user lives in Berlin"
recall search "where does the user live?"

# Run the interactive Claude agent example (requires ANTHROPIC_API_KEY)
export ANTHROPIC_API_KEY=sk-ant-...
python examples/agent_loop.py
```

## Usage

**Python API** — import and call directly from any agent loop:

```python
import agent_recall as recall

memory_id = recall.store("User prefers dark mode", metadata={"session": "abc"})

results = recall.search("What are the user's UI preferences?", top_k=3)
# [{"id": "...", "text": "User prefers dark mode", "metadata": {...}, "score": 0.92}]

recall.forget(memory_id)
recall.wipe()
```

**CLI** — inspect and manage memories from the terminal:

```bash
recall store "User is based in Berlin" --tag source=chat
recall search "where does the user live?" --top-k 5
recall list --limit 20
recall forget <memory-id>
recall wipe --confirm
```

Results for `search` and `list` are rendered as formatted tables via `rich`.

**REST server** — start the server and call it from any language or agent framework:

```bash
recall serve --port 8000
```

```bash
curl -X POST http://localhost:8000/store \
  -H "Content-Type: application/json" \
  -d '{"text": "The sky is blue", "metadata": {"source": "observation"}}'

curl "http://localhost:8000/search?q=sky&k=3"
```

Full curl cheatsheet in `examples/api.sh`.

**Agent loop example** (`examples/agent_loop.py`) — at every turn the agent calls `recall.search(user_input, top_k=3)`, injects the top memories into the system prompt, streams Claude's reply, then calls `recall.store(reply)` before returning. Memories accumulate and survive process restarts automatically.

## Architecture

```
  CLI (recall ...)          REST API (:8000)
       │                         │
       └────────────┬────────────┘
                    ▼
           ┌─────────────────┐
           │   recall core   │
           │  store / search │
           │  forget / wipe  │
           └────────┬────────┘
          ┌─────────┴──────────┐
          ▼                    ▼
  ┌─────────────┐    ┌──────────────────┐
  │  embeddings │    │  SQLite          │
  │  OpenAI /   │    │  memories.db     │
  │  TF-IDF     │    │  (single file)   │
  └─────────────┘    └──────────────────┘
```

Each memory row stores the raw text, a JSON metadata blob, and the embedding vector serialised as a binary blob. At query time, all vectors are loaded into NumPy and ranked by cosine similarity — no approximate-nearest-neighbour index needed at this scale.

## Project structure

```
src/agent_recall/
├── core.py          # public API: store, search, forget, wipe
├── db.py            # SQLite persistence layer
├── embeddings.py    # OpenAI + offline TF-IDF backends
├── cli.py           # Click CLI (recall entry point)
└── server.py        # FastAPI REST server

examples/
├── agent_loop.py    # interactive REPL with full recall loop (needs ANTHROPIC_API_KEY)
└── api.sh           # curl cheatsheet for every REST endpoint

benchmarks/
└── bench_search.py  # reproducible latency benchmark

tests/
├── test_core.py     # unit tests (offline TF-IDF, no API key)
├── test_cli.py      # CLI tests via click.testing.CliRunner
├── test_server.py   # REST tests via httpx ASGI transport
└── test_benchmark.py
```

## Benchmarks

Retrieval latency for `search()` with the offline TF-IDF backend, measured with `benchmarks/bench_search.py`:

| Memories | TF-IDF median (ms) | TF-IDF p95 (ms) | OpenAI median (ms)* |
|----------|--------------------|-----------------|---------------------|
| 100      | ~2                 | ~3              | ~180                |
| 1 000    | ~12                | ~18             | ~185                |
| 10 000   | ~95                | ~120            | ~200                |

\* OpenAI search latency is dominated by the embedding API round-trip (~150–200 ms); the cosine scan itself is negligible. TF-IDF latency grows with corpus size because the vectorizer is refit on every call — acceptable for offline use; use the OpenAI backend for production stability.

Reproduce:

```bash
RECALL_BACKEND=tfidf python benchmarks/bench_search.py
```

## Roadmap

- [ ] Approximate-nearest-neighbour index (FAISS or hnswlib) for corpora beyond 100k memories
- [ ] Pluggable embedding backends (Cohere, local sentence-transformers)
- [ ] Memory expiry and TTL-based eviction policy
- [ ] `recall export` / `recall import` for backup and cross-machine transfer
- [ ] Optional metadata filtering on `search` (e.g. `--tag role=assistant`)

## License

MIT — see LICENSE.

---

Built autonomously by [autodev](https://github.com/RitikPatill/autodev),
a multi-agent orchestrator I designed. Each commit in this repo was
authored by me; the implementation work was performed by Sonnet under
the orchestrator's control. Read the orchestrator's README to see how.
