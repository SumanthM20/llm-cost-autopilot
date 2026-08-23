# LLM Cost Autopilot

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.141-009688)
![Streamlit](https://img.shields.io/badge/Streamlit-1.62-FF4B4B)
![Tests](https://img.shields.io/badge/tests-36%2F36%20passing-brightgreen)
![Pyright](https://img.shields.io/badge/pyright-0%20errors-brightgreen)

## Executive Summary

Frontier-model APIs (GPT-4o, Opus) bleed budget when every request — no matter how trivial — gets routed to the biggest model. LLM Cost Autopilot sits in front of your chat completions and routes each prompt to the *cheapest model that can answer it correctly*, escalating in the background only when quality actually drops.

Result on seeded synthetic traffic: **59.1% cost reduction** vs. an all-Tier-3 baseline, with classifier routing overhead under 5ms per request.

## Architecture

```
Prompt
  │
  ▼
Fast Feature Extractor (lexical + TF-IDF)
  │
  ▼
ML Classifier  ───────────────────────────  <5ms inference
  │
  ▼
Model Registry (Tier 1 / Tier 2 / Tier 3)
  │
  ▼
Execution Adapter (mock or live provider)
  │
  ├──► Response returned to caller immediately
  │
  ▼
Background Quality Verifier ──► escalates + re-logs on quality drop
  │
  ▼
Async SQLite Audit Log
  │
  ▼
Streamlit KPI Dashboard
```

## Key Features

- **Sub-5ms complexity classifier** — hand-crafted lexical features + TF-IDF, sklearn pipeline with a self-training fallback (`src/classifier/`).
- **3-tier cost-aware routing** — Tier 1 (Claude Haiku / GPT-4o-mini), Tier 2 (Claude 3.5 Sonnet / GPT-4o), Tier 3 (Claude Opus / GPT-4o baseline) — see `src/config.py:MODEL_REGISTRY`.
- **Async shadow verification** — every response is checked against the Tier-3 baseline in a background task; quality drops trigger escalation without blocking the caller (`src/engine/verifier.py`).
- **Full audit trail** — every routing decision, cost, savings, and verification outcome logged to SQLite (`src/db/database.py`), visualized live in Streamlit.
- **Zero-cost mock mode** — deterministic mock adapter runs the whole pipeline with no API key; swap `mock=False` and a `preferred_provider` for live Anthropic/OpenAI calls.

## Quickstart

```bash
# 1. Install
pip install -r requirements.txt

# 2. Seed synthetic traffic (deterministic mock mode, no API key needed)
python scripts/seed_traffic.py --requests 300

# 3. Run the API
uvicorn src.api.main:app --port 8000

# 4. Run the dashboard (separate terminal)
streamlit run dashboard/app.py
```

### Docker Compose

```bash
docker-compose up --build
```

Starts `api` on `:8000` and `dashboard` on `:8501`, sharing a `data/autopilot.db` volume.

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/v1/chat/completions` | Classify prompt, route to cheapest adequate tier, execute, log, verify in background. Body: `{prompt, mock=true, preferred_provider?}` |
| `GET` | `/v1/stats` | Aggregate cost, savings, and routing stats across all logged requests |
| `GET` | `/v1/models` | List registered models, providers, tiers, and pricing |
| `GET` | `/v1/records` | Recent routing records (`?limit=50`) |

## Test & Validation

```bash
pytest -q                       # 36/36 passing
pyright src tests dashboard     # 0 errors
```
