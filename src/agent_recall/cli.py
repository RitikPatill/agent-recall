"""CLI entry-point for agent-recall."""
from __future__ import annotations

import click
from rich.console import Console
from rich.table import Table

_console = Console(width=200)

from agent_recall import core
from agent_recall import db


def _parse_tags(tag: tuple[str, ...]) -> dict:
    """Parse ('key=val', ...) into {'key': 'val'}. Skips malformed entries."""
    result = {}
    for item in tag:
        if "=" in item:
            k, _, v = item.partition("=")
            result[k.strip()] = v.strip()
    return result


@click.group()
def cli() -> None:
    """agent-recall: persistent semantic memory for LLM agents."""


@cli.command()
@click.argument("text")
@click.option("--tag", multiple=True, metavar="KEY=VALUE",
              help="Repeatable metadata tag, e.g. --tag source=web")
def store(text: str, tag: tuple[str, ...]) -> None:
    """Store a new memory snippet."""
    metadata = _parse_tags(tag)
    memory_id = core.store(text, metadata)
    click.echo(f"Stored memory: {memory_id}")


@cli.command()
@click.argument("query")
@click.option("--top-k", "-k", default=5, show_default=True,
              help="Number of results to return")
def search(query: str, top_k: int) -> None:
    """Search memories semantically."""
    results = core.search(query, top_k)
    if not results:
        click.echo("No memories found.")
        return

    table = Table(title="Search Results")
    table.add_column("rank", style="dim", width=4)
    table.add_column("id", width=10)
    table.add_column("score", width=7)
    table.add_column("text", width=62)
    table.add_column("tags")

    for i, r in enumerate(results, 1):
        text_display = r["text"][:60] + "…" if len(r["text"]) > 60 else r["text"]
        tags_display = str(r["metadata"]) if r["metadata"] else ""
        table.add_row(
            str(i),
            r["id"][:8],
            f"{r['score']:.3f}",
            text_display,
            tags_display,
        )
    _console.print(table)


@cli.command("list")
@click.option("--limit", "-n", default=20, show_default=True,
              help="Maximum number of memories to show")
def list_memories(limit: int) -> None:
    """List stored memories (most recent first)."""
    conn = db.get_conn()
    rows = conn.execute(
        "SELECT id, text, metadata, created_at FROM memories ORDER BY created_at DESC LIMIT ?",
        (limit,),
    ).fetchall()

    if not rows:
        click.echo("No memories stored.")
        return

    table = Table(title="Memories")
    table.add_column("id", width=10)
    table.add_column("created_at", width=22)
    table.add_column("text", width=62)
    table.add_column("tags")

    for row in rows:
        text_display = row["text"][:60] + "…" if len(row["text"]) > 60 else row["text"]
        table.add_row(
            row["id"][:8],
            row["created_at"],
            text_display,
            row["metadata"] if row["metadata"] != "{}" else "",
        )
    _console.print(table)


@cli.command()
@click.argument("memory_id")
def forget(memory_id: str) -> None:
    """Delete a memory by ID."""
    core.forget(memory_id)
    click.echo(f"Deleted memory: {memory_id}")


@cli.command()
@click.option("--confirm", is_flag=True, required=True,
              help="Must pass --confirm to wipe all memories.")
def wipe(confirm: bool) -> None:
    """Wipe ALL memories from the store."""
    conn = db.get_conn()
    count = conn.execute("SELECT COUNT(*) FROM memories").fetchone()[0]
    core.wipe()
    click.echo(f"Wiped {count} memory/memories.")


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True)
@click.option("--port", default=8000, show_default=True)
@click.option("--reload", is_flag=True, default=False, help="Auto-reload on code changes.")
def serve(host: str, port: int, reload: bool) -> None:
    """Start the FastAPI REST server."""
    import uvicorn
    uvicorn.run("agent_recall.server:app", host=host, port=port, reload=reload)
