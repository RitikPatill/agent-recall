"""Tests for the FastAPI REST server using httpx ASGI transport."""
import os

os.environ["RECALL_BACKEND"] = "tfidf"

import pytest
import httpx

import agent_recall.db as db_mod
import agent_recall.embeddings as emb_mod

pytestmark = pytest.mark.anyio


# Restrict to asyncio only — trio has version incompatibility in this environment
@pytest.fixture()
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Give each test a fresh DB and reset all cached state."""
    monkeypatch.setenv("RECALL_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setattr(db_mod, "_conn", None, raising=False)
    monkeypatch.setattr(emb_mod, "_vectorizer", None, raising=False)
    monkeypatch.setattr(emb_mod, "_corpus", [], raising=False)
    yield


@pytest.fixture()
async def client():
    from agent_recall.server import app
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as c:
        yield c


@pytest.mark.anyio
async def test_health(client):
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert "version" in data


@pytest.mark.anyio
async def test_store_returns_id(client):
    resp = await client.post("/store", json={"text": "hello"})
    assert resp.status_code == 200
    data = resp.json()
    assert isinstance(data["id"], str)
    assert len(data["id"]) > 0


@pytest.mark.anyio
async def test_store_with_metadata(client):
    resp = await client.post("/store", json={"text": "sample text with metadata", "metadata": {"k": "v"}})
    assert resp.status_code == 200
    assert "id" in resp.json()


@pytest.mark.anyio
async def test_search_finds_stored(client):
    await client.post("/store", json={"text": "hello world memory"})
    resp = await client.get("/search", params={"q": "hello", "k": 1})
    assert resp.status_code == 200
    results = resp.json()["results"]
    assert len(results) > 0
    assert "id" in results[0]
    assert "score" in results[0]


@pytest.mark.anyio
async def test_search_missing_q(client):
    resp = await client.get("/search")
    assert resp.status_code == 422


@pytest.mark.anyio
async def test_forget_removes_memory(client):
    store_resp = await client.post("/store", json={"text": "unique phrase about penguins"})
    mem_id = store_resp.json()["id"]

    del_resp = await client.delete(f"/forget/{mem_id}")
    assert del_resp.status_code == 200

    search_resp = await client.get("/search", params={"q": "unique phrase about penguins", "k": 5})
    ids = [r["id"] for r in search_resp.json()["results"]]
    assert mem_id not in ids


@pytest.mark.anyio
async def test_wipe_returns_count(client):
    for i in range(3):
        await client.post("/store", json={"text": f"memory {i}"})

    resp = await client.delete("/wipe")
    assert resp.status_code == 200
    assert resp.json()["deleted"] == 3
