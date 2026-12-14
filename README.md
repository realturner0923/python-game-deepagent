# Python game deep agent

A small [Deep Agents](https://docs.langchain.com/oss/python/deepagents/overview) app on LangGraph. You describe a game. The main agent does not write it. It delegates to two subagents:

1. **game-coder** writes one standard-library Python file under `games/`.
2. **qa-reviewer** reads that file, compiles it, and returns pass or revise.

If QA asks for changes, the coder gets one revision and QA reviews the file again.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env        # macOS/Linux: cp .env.example .env
```

Get a free key at [Google AI Studio](https://aistudio.google.com/app/apikey) and put it in `.env`:

```bash
GOOGLE_API_KEY=...
```

The default model is `google_genai:gemini-2.5-flash`, which is available on the Gemini API free tier.

## Free-tier limits

Google AI Studio's free tier caps requests per minute, requests per day, and tokens per minute. One game run makes several model calls (main agent, coder, QA, optional revision), so a handful of runs can use a day's quota.

The app stays inside the free tier by default:

- It paces calls to 10 requests per minute with a client-side rate limiter. Change this with `GEMINI_FREE_TIER_RPM`; set it to `0` to disable pacing.
- It retries rate-limit responses with exponential backoff (`GEMINI_MAX_RETRIES`, default `5`).
- If a request still fails with a quota error, the CLI prints a short explanation instead of a traceback.

For a higher daily quota, use `google_genai:gemini-2.5-flash-lite` or a billed key. Gemini 2.5 Pro has a much smaller free daily allowance, so it is not the default.

To save tokens on Flash models, set `GEMINI_THINKING_BUDGET=0`. Do not use `0` with Pro models.

## Run

```bash
python -m game_agent "a terminal snake game"
```

The reply includes the file path, how to start it, and the QA verdict. Run the game yourself:

```bash
python games/snake.py
```

Generated games stay local. `games/*.py` is gitignored.

## Other providers

Pass any LangChain `provider:model` string, or set `DEEP_AGENT_MODEL` in `.env`:

```bash
python -m game_agent "a terminal snake game" --model openai:gpt-4.1
python -m game_agent "a terminal snake game" --model anthropic:claude-sonnet-4-6
```

Set the matching key (`OPENAI_API_KEY` or `ANTHROPIC_API_KEY`) in `.env`.
