"""
examples/agent_loop.py — minimal REPL demonstrating the full recall loop.

Usage:
    export ANTHROPIC_API_KEY=sk-ant-...
    python examples/agent_loop.py
"""

import os
import sys

import anthropic
import agent_recall as recall

SYSTEM_BASE = (
    "You are a helpful assistant with persistent memory across sessions. "
    "Use the memories provided to give contextually relevant answers."
)


def build_system_prompt(memories: list[dict]) -> str:
    """Prepend retrieved memories to the base system prompt."""
    if not memories:
        return SYSTEM_BASE
    lines = ["Relevant memories (most similar first):"]
    for i, m in enumerate(memories, 1):
        lines.append(f"  {i}. {m['text']}  [score: {m['score']:.2f}]")
    return SYSTEM_BASE + "\n\n" + "\n".join(lines)


def main() -> None:
    # Fail fast if the API key is missing — avoids a confusing SDK error mid-loop
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("Error: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    client = anthropic.Anthropic()
    print("Agent Recall REPL  (type 'quit' or 'exit' to stop)\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye.")
            break

        if not user_input:
            continue
        if user_input.lower() in {"quit", "exit"}:
            print("Goodbye.")
            break

        # RECALL POINT 1: retrieve the most relevant past memories for this query
        # so the model can answer with context from previous sessions
        memories = recall.search(user_input, top_k=3)
        system = build_system_prompt(memories)

        # RECALL POINT 2: stream the reply from Claude, injecting memories via system prompt
        print("Assistant: ", end="", flush=True)
        chunks: list[str] = []
        with client.messages.stream(
            model="claude-sonnet-4-6",
            max_tokens=1024,
            system=system,
            messages=[{"role": "user", "content": user_input}],
        ) as stream:
            for delta in stream.text_stream:
                print(delta, end="", flush=True)
                chunks.append(delta)
        print()  # newline after streamed reply

        full_reply = "".join(chunks)

        # RECALL POINT 3: persist the assistant reply (not the user message — storing
        # questions would pollute retrieval with noise rather than knowledge)
        recall.store(full_reply, metadata={"role": "assistant"})


if __name__ == "__main__":
    main()
