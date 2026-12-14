"""Tools the QA subagent can call without running the game."""

from __future__ import annotations

import py_compile
from pathlib import Path

from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GAMES_DIR = PROJECT_ROOT / "games"


@tool
def check_python(path: str) -> str:
    """Compile a Python file under games/ and report syntax errors.

    Accepts a virtual path such as /games/snake.py or a relative path
    such as games/snake.py. Does not execute the file.
    """
    raw = path.strip().replace("\\", "/")
    if raw.startswith("/"):
        if not raw.startswith("/games/"):
            return f"Refused: {path} is outside the games directory."
        relative = raw[len("/games/") :]
    elif raw.startswith("games/"):
        relative = raw[len("games/") :]
    else:
        relative = raw
    candidate = (GAMES_DIR / relative).resolve()
    try:
        candidate.relative_to(GAMES_DIR.resolve())
    except ValueError:
        return f"Refused: {path} is outside the games directory."
    if candidate.suffix != ".py":
        return f"Refused: {path} is not a .py file."
    if not candidate.is_file():
        return f"Missing file: {candidate.relative_to(PROJECT_ROOT).as_posix()}"
    try:
        py_compile.compile(str(candidate), doraise=True)
    except py_compile.PyCompileError as exc:
        return f"Syntax error in {candidate.name}:\n{exc.msg}"
    return f"Compiles: {candidate.relative_to(PROJECT_ROOT).as_posix()}"
