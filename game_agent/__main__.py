"""Run the game deep agent from the command line."""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage

from game_agent.agent import (
    DEFAULT_MODEL,
    build_agent,
    has_google_api_key,
    is_google_ai_studio,
    resolve_model,
)
from game_agent.tools import PROJECT_ROOT


class _ModelCallCounter(BaseCallbackHandler):
    def __init__(self) -> None:
        self.calls = 0

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        self.calls += 1


def _google_error_message(exc: BaseException) -> str | None:
    text = f"{type(exc).__name__}: {exc}".lower()
    if any(
        marker in text
        for marker in ("resource_exhausted", "429", "quota", "rate limit", "rate_limit")
    ):
        return (
            "Google AI Studio rejected a request because a free-tier limit was reached.\n"
            "The free tier has per-minute and per-day caps, and one game run makes several "
            "model calls.\n"
            "Wait for the quota to reset, lower GEMINI_FREE_TIER_RPM, switch to a smaller "
            "model, or use a billed key.\n"
            "Limits: https://ai.google.dev/gemini-api/docs/rate-limits"
        )
    if any(
        marker in text
        for marker in (
            "api key not valid",
            "api_key_invalid",
            "invalid api key",
            "unauthenticated",
            "permission_denied",
        )
    ):
        return (
            "Google AI Studio rejected the API key.\n"
            "Check GOOGLE_API_KEY (or GEMINI_API_KEY) in .env. "
            "Create a key at https://aistudio.google.com/app/apikey"
        )
    if "model" in text and any(
        marker in text for marker in ("not found", "not_found", "not supported", "does not exist")
    ):
        return (
            "Google AI Studio does not offer that model for this key.\n"
            "Try google_genai:gemini-2.5-flash or google_genai:gemini-2.5-flash-lite. "
            "See https://ai.google.dev/gemini-api/docs/models"
        )
    return None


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
    if is_google_ai_studio(model) and not has_google_api_key():
        print(
            "Set GOOGLE_API_KEY (or GEMINI_API_KEY) from "
            "https://aistudio.google.com/app/apikey, or pass --model for another provider.",
            file=sys.stderr,
        )
        return 2
    if model.startswith("openai:") and not os.environ.get("OPENAI_API_KEY"):
        print("Set OPENAI_API_KEY, or pass --model for another provider.", file=sys.stderr)
        return 2
    if model.startswith("anthropic:") and not os.environ.get("ANTHROPIC_API_KEY"):
        print("Set ANTHROPIC_API_KEY, or pass --model for another provider.", file=sys.stderr)
        return 2

    agent = build_agent(model)
    counter = _ModelCallCounter()
    try:
        result = agent.invoke(
            {"messages": [{"role": "user", "content": request}]},
            config={"callbacks": [counter]},
        )
    except Exception as exc:
        hint = _google_error_message(exc) if is_google_ai_studio(model) else None
        if hint is None:
            raise
        print(hint, file=sys.stderr)
        return 1
    print(_final_text(result))
    if is_google_ai_studio(model):
        print(f"\nModel calls this run: {counter.calls}")
    print(f"\nGames directory: {PROJECT_ROOT / 'games'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
