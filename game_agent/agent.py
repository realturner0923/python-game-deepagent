"""Deep agent with a game-coder subagent and a QA subagent."""

from __future__ import annotations

import os
from pathlib import Path

from deepagents import create_deep_agent
from deepagents.backends import FilesystemBackend
from deepagents.middleware import FilesystemMiddleware

from game_agent.tools import PROJECT_ROOT, check_python

DEFAULT_MODEL = "openai:gpt-4.1"

MAIN_PROMPT = """\
You coordinate two specialists to deliver one playable Python game.

For every request:
1. Call the game-coder subagent. Tell it the game idea and the exact file path to write, under /games/, using a short snake_case name ending in .py.
2. Call the qa-reviewer subagent with that same path. It must read the file and run check_python.
3. If the review verdict is revise, call game-coder once more with the issues, then call qa-reviewer again.
4. Stop after that second review. Do not keep looping.
5. Reply with the file path, the command to run it, the controls, and the QA verdict.

Do not write the game yourself. Delegate the code and the review.
"""

GAME_CODER_PROMPT = """\
You write one small Python game as a single file.

Rules:
- Use only the Python standard library unless the task explicitly asks for another library.
- The file must run with `python <file>` and must be playable from a terminal or a simple window.
- Include a module docstring that lists the controls and how to quit.
- Write the file with write_file. If a review asks for fixes, edit that same file.
- Keep the game short enough to read in one sitting: one file, no package layout.
- Prefer a clear game loop, a way to lose or win, and a way to exit.
- Do not claim the game works. Say which path you wrote and how to start it.
"""

QA_PROMPT = """\
You review Python game code. You do not rewrite it.

Steps:
1. Read the file you were given.
2. Call check_python on that path.
3. Look for syntax errors, crashes on startup, a missing way to quit, an unreachable win or loss, and controls the docstring does not mention.
4. Reply with exactly two sections:

Verdict: pass
or
Verdict: revise

Issues:
- one bullet per problem, or "none"

A syntax error or a game that cannot be started is always "revise". Style nits are not enough to fail a game that compiles and can be played.
"""


def resolve_model(model: str | None = None) -> str:
    """Return a provider:model string from the argument or the environment."""
    chosen = model or os.environ.get("DEEP_AGENT_MODEL") or DEFAULT_MODEL
    return chosen.strip()


def build_agent(model: str | None = None, *, root_dir: Path | None = None):
    """Create the deep agent. The model is not called until invoke or stream."""
    root = (root_dir or PROJECT_ROOT).resolve()
    backend = FilesystemBackend(root_dir=str(root), virtual_mode=True)
    chosen = resolve_model(model)
    read_only = FilesystemMiddleware(
        backend=backend,
        tools=["read_file", "ls", "glob", "grep"],
    )
    writer = FilesystemMiddleware(
        backend=backend,
        tools=["read_file", "ls", "glob", "grep", "write_file", "edit_file"],
    )
    game_coder = {
        "name": "game-coder",
        "description": (
            "Writes or revises one single-file Python game under /games/. "
            "Use this whenever the user wants a game implemented or a review's issues fixed."
        ),
        "system_prompt": GAME_CODER_PROMPT,
        "middleware": [writer],
    }
    qa_reviewer = {
        "name": "qa-reviewer",
        "description": (
            "Reviews a Python game file for syntax errors and playability. "
            "Use this after game-coder writes or updates a file. Pass the file path."
        ),
        "system_prompt": QA_PROMPT,
        "tools": [check_python],
        "middleware": [read_only],
    }
    return create_deep_agent(
        model=chosen,
        system_prompt=MAIN_PROMPT,
        backend=backend,
        subagents=[game_coder, qa_reviewer],
    )
