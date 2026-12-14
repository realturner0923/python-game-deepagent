# Python game deep agent

A small [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) app on LangGraph. You describe a game. The main agent does not write it. It delegates to two subagents:

1. **game-coder** writes one standard-library Python file under `games/`.
2. **qa-reviewer** reads that file, compiles it, and returns pass or revise.

If QA asks for changes, the coder gets one revision and QA reviews the file again.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

Put your key in `.env`:

```bash
OPENAI_API_KEY=sk-...
```

The default model is `openai:gpt-4.1`. To use another LangChain `provider:model` string:

```bash
DEEP_AGENT_MODEL=anthropic:claude-sonnet-4-6
```

## Run

```bash
python -m game_agent "a terminal snake game"
```

The reply includes the file path, how to start it, and the QA verdict. Run the game yourself:

```bash
python games\snake.py
```

Generated games stay local. `games/*.py` is gitignored.
