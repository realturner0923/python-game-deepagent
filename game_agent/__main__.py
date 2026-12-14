"""Run the game deep agent from the command line."""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_core.messages import AIMessage

from game_agent.agent import DEFAULT_MODEL, build_agent, resolve_model
from game_agent.tools import PROJECT_ROOT


def _final_text(result: dict) -> str:
    for message in reversed(result.get("messages", [])):
        if isinstance(message, AIMessage) and message.content and not message.tool_calls:
            content = message.content
            if isinstance(content, str):
                return content
            parts = []
            for block in content:
                if isinstance(block, str):
                    parts.append(block)
                elif isinstance(block, dict) and block.get("type") == "text":
                    parts.append(block.get("text", ""))
            text = "\n".join(part for part in parts if part).strip()
            if text:
                return text
    return "The agent finished without a final message."


def main(argv: list[str] | None = None) -> int:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(
        description="Ask a deep agent for a Python game. A coder writes it and QA reviews it.",
    )
    parser.add_argument(
        "request",
        nargs="?",
        help="Game to build. Example: a terminal snake game",
    )
    parser.add_argument(
        "--model",
        default=None,
        help=f"provider:model string. Defaults to $DEEP_AGENT_MODEL or {DEFAULT_MODEL}.",
    )
    args = parser.parse_args(argv)
    request = args.request or input("What game should I build? ").strip()
    if not request:
        print("A game request is required.", file=sys.stderr)
        return 2
    model = resolve_model(args.model)
    if model.startswith("openai:") and not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY, or pass --model for another provider.", file=sys.stderr)
        return 2
    if model.startswith("anthropic:") and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY, or pass --model for another provider.", file=sys.stderr)
        return 2

    agent = build_agent(model)
    result = agent.invoke({"messages": [{"role": "user", "content": request}]})
    print(_final_text(result))
    print(f"\nGames directory: {PROJECT_ROOT / 'games'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
