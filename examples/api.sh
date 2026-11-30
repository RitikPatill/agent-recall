#!/usr/bin/env bash
# Agent Recall REST API — curl examples
# Start server first: recall serve --port 8000

BASE=http://localhost:8000

# Health check
curl "$BASE/health"

# Store a memory
curl -X POST "$BASE/store" \
  -H "Content-Type: application/json" \
  -d '{"text": "The sky is blue", "metadata": {"source": "observation"}}'

# Store a memory without metadata
curl -X POST "$BASE/store" \
  -H "Content-Type: application/json" \
  -d '{"text": "Water boils at 100 degrees Celsius"}'

# Search (top 3 results)
curl "$BASE/search?q=sky&k=3"

# Search (default top 5)
curl "$BASE/search?q=temperature"

# Forget a memory (replace MEMORY-ID-HERE with an actual ID)
curl -X DELETE "$BASE/forget/MEMORY-ID-HERE"

# Wipe all memories
curl -X DELETE "$BASE/wipe"
