"""Tests for the Click CLI using CliRunner."""
import os

os.environ["RECALL_BACKEND"] = "tfidf"

import pytest
from click.testing import CliRunner

import agent_recall.db as db_mod
import agent_recall.embeddings as emb_mod
from agent_recall.cli import cli


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    """Give each test a fresh DB and reset all cached singletons."""
    monkeypatch.setenv("RECALL_DB_PATH", str(tmp_path / "test.db"))
    monkeypatch.setenv("RECALL_BACKEND", "tfidf")
    monkeypatch.setattr(db_mod, "_conn", None, raising=False)
    monkeypatch.setattr(emb_mod, "_vectorizer", None, raising=False)
    monkeypatch.setattr(emb_mod, "_corpus", [], raising=False)
    yield
    if db_mod._conn:
        db_mod._conn.close()
        db_mod._conn = None


def test_store_command():
    runner = CliRunner()
    result = runner.invoke(cli, ["store", "hello world"])
    assert result.exit_code == 0
    # Output should contain a UUID-like string (8 hex chars separated by -)
    assert "Stored memory:" in result.output
    # UUID has dashes
    assert "-" in result.output


def test_search_command():
    runner = CliRunner()
    runner.invoke(cli, ["store", "the cat sat on the mat"])
    result = runner.invoke(cli, ["search", "cat mat"])
    assert result.exit_code == 0
    assert "cat sat on the mat" in result.output


def test_list_command():
    runner = CliRunner()
    runner.invoke(cli, ["store", "memory alpha"])
    runner.invoke(cli, ["store", "memory beta"])
    runner.invoke(cli, ["store", "memory gamma"])
    result = runner.invoke(cli, ["list"])
    assert result.exit_code == 0
    assert "memory alpha" in result.output
    assert "memory beta" in result.output
    assert "memory gamma" in result.output


def test_forget_command():
    runner = CliRunner()
    store_result = runner.invoke(cli, ["store", "unique penguin memory"])
    # Extract the memory ID from the output line "Stored memory: <uuid>"
    memory_id = store_result.output.strip().split("Stored memory: ")[-1].strip()

    forget_result = runner.invoke(cli, ["forget", memory_id])
    assert forget_result.exit_code == 0
    assert memory_id in forget_result.output

    search_result = runner.invoke(cli, ["search", "unique penguin memory"])
    assert memory_id[:8] not in search_result.output


def test_wipe_requires_confirm():
    runner = CliRunner()
    result = runner.invoke(cli, ["wipe"])
    assert result.exit_code != 0


def test_wipe_with_confirm():
    runner = CliRunner()
    runner.invoke(cli, ["store", "memory one"])
    runner.invoke(cli, ["store", "memory two"])
    result = runner.invoke(cli, ["wipe", "--confirm"])
    assert result.exit_code == 0
    assert "2" in result.output


def test_tag_roundtrip():
    runner = CliRunner()
    runner.invoke(cli, ["store", "tagged snippet", "--tag", "source=test"])
    result = runner.invoke(cli, ["list"])
    assert result.exit_code == 0
    assert "source" in result.output
    assert "test" in result.output
