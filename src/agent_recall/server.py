"""FastAPI REST server for agent-recall (M4)."""
from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from agent_recall import __version__
from agent_recall import core
from agent_recall import db

app = FastAPI(title="agent-recall", version=__version__)


# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------

class StoreRequest(BaseModel):
    text: str
    metadata: dict[str, Any] = {}


class MemoryOut(BaseModel):
    id: str
    text: str
    metadata: dict[str, Any]
    score: float | None = None


class StoreResponse(BaseModel):
    id: str


class SearchResponse(BaseModel):
    results: list[MemoryOut]


class WipeResponse(BaseModel):
    deleted: int


class HealthResponse(BaseModel):
    status: str
    version: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse)
async def health() -> HealthResponse:
    """Return server health and version."""
    return HealthResponse(status="ok", version=__version__)


@app.post("/store", response_model=StoreResponse)
async def store(req: StoreRequest) -> StoreResponse:
    """Embed and persist a memory snippet."""
    memory_id = core.store(req.text, req.metadata)
    return StoreResponse(id=memory_id)


@app.get("/search", response_model=SearchResponse)
async def search(q: str, k: int = 5) -> SearchResponse:
    """Return the k most semantically similar memories."""
    results = core.search(q, top_k=k)
    return SearchResponse(
        results=[
            MemoryOut(
                id=r["id"],
                text=r["text"],
                metadata=r["metadata"],
                score=r["score"],
            )
            for r in results
        ]
    )


@app.delete("/forget/{memory_id}")
async def forget(memory_id: str) -> dict:
    """Delete a memory by ID (idempotent)."""
    core.forget(memory_id)
    return {"deleted": memory_id}


@app.delete("/wipe", response_model=WipeResponse)
async def wipe() -> WipeResponse:
    """Wipe all memories and return the count deleted."""
    conn = db.get_conn()
    count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    core.wipe()
    return WipeResponse(deleted=count)
