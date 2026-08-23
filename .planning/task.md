- [x] src/config.py: ModelConfig model + registry (tier1/2/3 x openai/anthropic/mock)
- [x] src/adapters/base.py: LLMResponse + async send_request() with deterministic mock
- [x] tests/test_adapters.py: registry validity, cost math, mock execution
- [x] run pytest, confirm green (11 passed)

## Phase 2
- [x] src/classifier/features.py: extract_features()
- [x] src/classifier/dataset.py: 180+ labeled synthetic prompts (60/tier)
- [x] src/classifier/model.py: PromptComplexityClassifier (train/predict/predict_with_confidence/save/load + self-train fallback)
- [x] tests/test_classifier.py: feature edge cases, >80% held-out accuracy, <10ms inference, tier consistency
- [x] run pytest, confirm green (24 passed total)
- [x] run pyright, confirm clean (0 errors src + tests)

## Phase 3 & 5
- [x] src/config.py: get_tier3_baseline_config() helper
- [x] src/db/database.py: routing_records schema + init_db/save_routing_record/update_verification/get_stats/get_recent_records
- [x] src/engine/verifier.py: QualityVerifier.verify_response (tier3 auto-pass, tier1/2 heuristic scoring + escalation)
- [x] src/api/main.py: FastAPI app, CORS, lifespan init_db, POST /v1/chat/completions, GET /v1/stats /v1/models /v1/records
- [x] tests/test_engine.py: tier3 auto-pass, escalation on poor match, pass on good match
- [x] tests/test_api.py: full flow, tier routing + cost, background verification updates DB, stats cumulative savings, models listing
- [x] run pytest, confirm green (32 passed total)
- [x] run pyright, confirm clean (0 errors src + tests)

## Phase 4 & 6
- [x] dashboard/app.py: KPI cards, cumulative cost line chart, tier breakdown donut, cost-per-tier bar chart, filterable audit table, refresh button
- [x] scripts/seed_traffic.py: --requests N, weighted tier traffic, terminal summary table
- [x] Dockerfile: uvicorn CMD, requirements.txt
- [x] docker-compose.yml: api + dashboard services, shared data/ volume
- [x] tests/test_dashboard.py: load/stats/figures/audit-table smoke tests against real SQLite
- [x] pyrightconfig.json: scoped relaxation for pandas/plotly stub noise in dashboard/ only
- [x] .gitignore added (.venv/, data/, models/, __pycache__/, .pytest_cache/)
- [x] run pytest, confirm green (36 passed total)
- [x] run pyright, confirm clean (0 errors, full project)
- [x] seed_traffic.py spot-checked at 300 requests: 55-61% savings, 0% escalation (target: ~50-70% / <5%)
