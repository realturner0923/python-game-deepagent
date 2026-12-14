"""Checks that do not call a model."""

import pytest

from game_agent.agent import build_agent, build_chat_model, resolve_model
from game_agent.tools import GAMES_DIR, check_python


def test_default_model_is_google_ai_studio(monkeypatch):
    monkeypatch.delenv("DEEP_AGENT_MODEL", raising=False)
    assert resolve_model() == "google_genai:gemini-2.5-flash"


def test_environment_model_wins(monkeypatch):
    monkeypatch.setenv("DEEP_AGENT_MODEL", "openai:gpt-4.1")
    assert resolve_model() == "openai:gpt-4.1"


@pytest.mark.parametrize(
    "given",
    [
        "google:gemini-2.5-flash",
        "gemini:gemini-2.5-flash",
        "gemini-2.5-flash",
        "google_genai:gemini-2.5-flash",
    ],
)
def test_gemini_spellings_resolve_to_google_genai(given):
    assert resolve_model(given) == "google_genai:gemini-2.5-flash"


def test_google_model_gets_free_tier_controls(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_FREE_TIER_RPM", raising=False)
    monkeypatch.delenv("GEMINI_MAX_RETRIES", raising=False)
    model = build_chat_model("google_genai:gemini-2.5-flash")
    assert model.max_retries == 5
    assert model.rate_limiter is not None


def test_rate_limiter_can_be_disabled(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_FREE_TIER_RPM", "0")
    assert build_chat_model("google_genai:gemini-2.5-flash").rate_limiter is None


def test_build_agent_accepts_the_free_tier_model(monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.delenv("DEEP_AGENT_MODEL", raising=False)
    agent = build_agent()
    assert "model" in agent.get_graph().nodes


def test_check_python_refuses_paths_outside_games(tmp_path):
    outside = tmp_path / "notes.py"
    outside.write_text("print('no')\n", encoding="utf-8")
    result = check_python.invoke({"path": str(outside)})
    assert result.startswith("Refused:")


def test_check_python_compiles_a_game():
    game = GAMES_DIR / "test_compile_tmp.py"
    game.write_text("print('ok')\n", encoding="utf-8")
    try:
        result = check_python.invoke({"path": "/games/test_compile_tmp.py"})
        assert result.startswith("Compiles:")
    finally:
        game.unlink(missing_ok=True)


def test_google_error_hints():
    from game_agent.__main__ import _google_error_message

    quota = _google_error_message(Exception("429 RESOURCE_EXHAUSTED: quota exceeded"))
    assert "free-tier limit" in quota
    auth = _google_error_message(Exception("400 API_KEY_INVALID: API key not valid"))
    assert "rejected the API key" in auth
    missing = _google_error_message(Exception("404 model gemini-9 not found"))
    assert "does not offer that model" in missing
    assert _google_error_message(ValueError("boom")) is None
