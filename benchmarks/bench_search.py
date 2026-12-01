"""
Benchmark: recall.search() latency at 100 / 1,000 / 10,000 memories.

Usage:
    RECALL_BACKEND=tfidf python benchmarks/bench_search.py

The seeding phase inserts rows via a single batch embed() call (one TF-IDF
fit over the full corpus) so we avoid the O(N²) refit penalty that normal
recall.store() would incur. The timed phase calls recall.search() normally.
"""
from __future__ import annotations

import os
import random
import statistics
import tempfile
import time
import uuid
from datetime import datetime

os.environ.setdefault("RECALL_BACKEND", "tfidf")

import numpy as np  # noqa: E402

import agent_recall as recall  # noqa: E402
from agent_recall import db as _db  # noqa: E402
from agent_recall import embeddings as _emb  # noqa: E402

WORD_POOL = [
    "agent", "memory", "search", "store", "recall", "embed", "query",
    "language", "model", "context", "session", "data", "text", "vector",
    "user", "system", "prompt", "result", "score", "index", "file",
    "token", "inference", "output", "input", "loop", "task", "action",
    "tool", "call", "response", "request", "api", "key", "value",
    "object", "list", "table", "schema", "column", "row", "byte",
    "numpy", "float", "matrix", "cosine", "similarity", "corpus",
    "fit", "transform", "sparse", "dense", "dimension",
]

random.seed(42)


def _random_sentence() -> str:
    length = random.randint(5, 12)
    return " ".join(random.choices(WORD_POOL, k=length))


def _reset_module_state(db_path: str) -> None:
    """Close any open DB connection, reset TF-IDF state, point at db_path."""
    if _db._conn is not None:
        try:
            _db._conn.close()
        except Exception:
            pass
        _db._conn = None
    _emb._corpus = []
    _emb._vectorizer = None
    os.environ["RECALL_DB_PATH"] = db_path


def _seed_fast(texts: list[str]) -> None:
    """Batch-embed texts (single TF-IDF fit) and insert directly into the DB."""
    # One call to embed() fits the vectorizer on all N texts at once — O(N),
    # not O(N²) like calling recall.store() in a loop would be.
    vecs = _emb.embed(texts)
    conn = _db.get_conn()
    now = datetime.utcnow().isoformat()
    conn.executemany(
        "INSERT INTO memories (id, text, embedding, metadata, created_at)"
        " VALUES (?,?,?,?,?)",
        [
            (str(uuid.uuid4()), text, vecs[i].astype(np.float32).tobytes(), "{}", now)
            for i, text in enumerate(texts)
        ],
    )
    conn.commit()


def measure(query: str, runs: int = 10) -> list[float]:
    """Return elapsed ms for each of `runs` consecutive recall.search() calls."""
    times: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        recall.search(query, top_k=5)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench(n: int) -> dict[str, float]:
    """Benchmark search() at n memories.

    Returns a dict with keys: n, median_ms, p95_ms.
    """
    tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
    tmp.close()

    _reset_module_state(tmp.name)
    texts = [_random_sentence() for _ in range(n)]
    _seed_fast(texts)

    times = measure("agent memory search query", runs=10)

    # 95th-percentile via linear interpolation across 100 quantiles
    p95 = statistics.quantiles(times, n=20)[18]

    return {
        "n": float(n),
        "median_ms": statistics.median(times),
        "p95_ms": p95,
    }


if __name__ == "__main__":
    print("| Memories | TF-IDF median (ms) | TF-IDF p95 (ms) |")
    print("|----------|-------------------|-----------------|")
    for n in [100, 1_000, 10_000]:
        r = bench(n)
        print(f"| {int(r['n']):>8,} | {r['median_ms']:>17.1f} | {r['p95_ms']:>15.1f} |")
