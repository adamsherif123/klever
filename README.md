# Klever

An AI agent that builds specialised AI agents for businesses.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn api.main:app --reload
```

## Run tests

```bash
pytest tests/
```

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `DATABASE_URL` | `sqlite:///./klever.db` | SQLAlchemy DSN. Set to a Postgres DSN to switch databases. |
| `SQL_ECHO` | `false` | Set to `true` to log all SQL statements. |
| `ANTHROPIC_API_KEY` | — | Required for LLM calls (discovery agent, sandbox). |
| `KLEVER_CONCURRENCY_LIMIT` | `10` | Max files processed simultaneously by the streaming run endpoint. |
# klever
