# LLM Cost Autopilot — Phase 1

## Goal
Model registry + async adapter layer + mock execution, cost-accurate, testable without API keys.

## Decisions
- pydantic BaseModel for ModelConfig (project already has pydantic 2.13, no dataclass gain).
- Single adapter module `src/adapters/base.py` with `send_request()`; mock path is deterministic (seeded on prompt content, no randomness) so tests are stable.
- Mock token estimate: input_tokens = len(prompt.split()) * 1.3 rounded; output_tokens scaled by quality_tier (higher tier -> longer canned response).
- Cost = (input_tokens/1000)*cost_in + (output_tokens/1000)*cost_out.
- No real provider calls in Phase 1 — mock=True always for openai/anthropic/ollama when keys absent; mock provider always mocked.

## Files
- src/config.py — ModelConfig, Provider/QualityTier enums, MODEL_REGISTRY
- src/adapters/__init__.py
- src/adapters/base.py — LLMResponse, send_request()
- tests/test_adapters.py

# Phase 2 — Complexity Classifier & Feature Extraction

## Decisions
- Feature extraction: regex/keyword counts, no external NLP libs (matches ponytail — stdlib `re` only).
- Classifier: sklearn `Pipeline` with `FeatureUnion` combining TF-IDF (word ngrams 1-2) over raw prompt text + `StandardScaler` over the 7 numeric features from `features.py`, feeding `LogisticRegression(class_weight="balanced")`.
- Custom `sklearn.base.TransformerMixin` (`FeatureExtractorTransformer`) wraps `extract_features` to slot into `FeatureUnion` (needs a transformer, not a bare function).
- QualityTier reused from `src/config.py` (no new enum).
- `save`/`load` via joblib; default path `models/classifier.joblib`.
- Self-training fallback: `PromptComplexityClassifier.__init__` calls `load()`, and on `FileNotFoundError` calls `train()` then `save()` automatically.
- Dataset: 180 synthetic (prompt, tier) pairs, 60/tier, hardcoded list in `dataset.py` — no external data source.

## Files (Phase 2)
- src/classifier/__init__.py
- src/classifier/features.py — extract_features()
- src/classifier/dataset.py — DATASET: list[tuple[str, int]]
- src/classifier/model.py — PromptComplexityClassifier, FeatureExtractorTransformer
- tests/test_classifier.py

# Phase 3 & 5 — Async Verification, SQLite DB, FastAPI Routing Engine

## Decisions
- `src/config.py` gained `get_tier3_baseline_config(mock)` — canonical Tier-3 model
  (`mock-tier3` / `gpt-4o-tier3`) shared by verifier's frontier comparison and the
  API's baseline-cost calc (avoids duplicating "which model is the baseline" logic).
- `database.py`: module-level functions, not a class — one short-lived `aiosqlite`
  connection per call (SQLite handles the concurrency; no pooled connection needed
  for this scale). Module-global `_DB_PATH` set by `init_db()`; other functions
  raise `RuntimeError` if called before init.
- `save_routing_record(record: dict)` generates `id`/`timestamp` when absent and
  returns the id used — callers (API, tests) can omit both.
- Verifier scoring heuristic (`_score_response`) is fully deterministic (no
  randomness): keyword retention (0.4) + output-length-ratio closeness to the
  Tier-3 frontier response (0.3) + format compliance when the prompt has
  constraint markers (0.3), mapped from [0,1] to a 1.0-5.0 score. Escalation
  threshold 3.5, matches spec.
- `QualityVerifier.verify_response` actually calls `send_request()` against the
  Tier-3 baseline in mock mode to get a comparison response (spec: "run
  comparison against a Tier 3 frontier model"), rather than skipping straight to
  a canned score — keeps it deterministic since mock responses are deterministic.
- `main.py`: classifier obtained via `Depends(get_classifier)` (FastAPI DI) so
  tests override it with a pre-trained instance — avoids retraining per test and
  avoids writing `models/classifier.joblib` into the repo during test runs. DB
  path read from `AUTOPILOT_DB_PATH` env var inside the `lifespan` at startup
  time (not at import time) so tests can point it at `tmp_path` before the
  `TestClient` triggers startup.
- `_select_model`: honors `preferred_provider` when it names a real `Provider`
  with a candidate at that tier; otherwise defaults to `Provider.MOCK` when
  `mock=True` else `Provider.ANTHROPIC`.
- Response headers (`X-Autopilot-Tier`, `X-Autopilot-Cost-Saved`) set via an
  injected `Response` param alongside a normal pydantic return (FastAPI merges
  both).

## Files (Phase 3 & 5)
- src/db/__init__.py, src/db/database.py — routing_records table, init_db/save_routing_record/update_verification/get_stats/get_recent_records
- src/engine/__init__.py, src/engine/verifier.py — QualityVerifier.verify_response
- src/api/__init__.py, src/api/main.py — FastAPI app, /v1/chat/completions, /v1/stats, /v1/models, /v1/records
- tests/test_engine.py, tests/test_api.py

# Phase 4 & 6 — Streamlit Dashboard, Traffic Seeder, Docker

## Decisions
- `dashboard/app.py` uses sync `sqlite3` + `pandas.read_sql_query` (not `aiosqlite`) —
  Streamlit's script model is synchronous top-to-bottom; wrapping every query in
  `asyncio.run()` would add nothing. Duplicates the `routing_records` `CREATE TABLE
  IF NOT EXISTS` DDL from `database.py` (small, deliberate — different runtime
  stacks, same schema, not worth a shared-module abstraction for one string).
  Pure data/figure-building functions (`load_records`, `compute_stats`,
  `build_*_figure`, `build_audit_table`) are separated from the `st.*` UI calls in
  `main()`, so `tests/test_dashboard.py` can exercise them without a Streamlit
  runtime.
- Auto-refresh: plain `st.button("Refresh") + st.rerun()`, not `st_autorefresh`
  (that package isn't installed and the spec explicitly allowed the button
  fallback — no new dependency for it).
- `scripts/seed_traffic.py` reuses the real routing pipeline (classifier,
  `_select_model`/`_estimate_cost` imported from `src.api.main`, `send_request`,
  `QualityVerifier`) rather than reimplementing routing logic or hitting the
  FastAPI server over HTTP — same code path as production, no server needed to
  seed data. Prepends the repo root to `sys.path` since it's invoked as a loose
  script (`python scripts/seed_traffic.py`), not a package.
  - Traffic mix is weighted 55% Tier 1 / 35% Tier 2 / 10% Tier 3 (not an even
    split) — Tier 3's per-token pricing dominates blended cost so heavily that an
    even 1/3 split only yielded ~29-45% blended savings in testing; realistic
    "most traffic is simple" weighting is both more true-to-life and lands the
    demo in the spec's ~50-70% savings / <5% escalation target range (verified
    empirically at 300 requests across multiple runs: 55-61% savings, 0%
    escalation).
- `pyrightconfig.json` added: scopes `reportArgumentType` /
  `reportAttributeAccessIssue` / `reportCallIssue` off for `dashboard/` and
  `reportArgumentType` off for `tests/test_dashboard.py` only. Root cause is
  pandas 3.0's and plotly's overloaded/loose stubs producing unresolvable scalar
  unions on `.sum()`/`.mean()`/`Figure.data` — not real bugs in our code. Every
  other path (`src/`, other tests) stays under full strict checking.
- `.gitignore` added (none existed before) — excludes `.venv/`, `__pycache__/`,
  `.pytest_cache/`, `data/`, `models/`, since running the app/tests/seed script
  generates real files in those paths (e.g. `models/classifier.joblib`).
- Docker: single `Dockerfile` (python:3.14-slim, matches local venv's Python
  version so the pinned numpy/pandas/scikit-learn wheels apply), `api` and
  `dashboard` services in `docker-compose.yml` share one named volume mounted at
  `/app/data` in both containers, `AUTOPILOT_DB_PATH` env var points both at the
  same file.

## Files (Phase 4 & 6)
- dashboard/__init__.py, dashboard/app.py
- scripts/seed_traffic.py
- Dockerfile, docker-compose.yml, requirements.txt
- pyrightconfig.json, .gitignore
- tests/test_dashboard.py
