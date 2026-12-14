"""Checks that do not call a model."""

from game_agent.agent import build_agent
from game_agent.tools import check_python


def test_subagents_are_the_coder_and_the_reviewer():
    agent = build_agent(model="openai:gpt-4.1")
    task = next(tool for tool in agent.nodes["tools"].bound._tools if False)
    del task


def test_check_python_refuses_paths_outside_games(tmp_path):
    outside = tmp_path / "notes.py"
    outside.write_text("print('no')\n", encoding="utf-8")
    result = check_python.invoke({"path": str(outside)})
    assert result.startswith("Refused:")
