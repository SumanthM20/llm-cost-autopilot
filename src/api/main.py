"""FastAPI routing engine: classify prompt, route to cheapest adequate model, verify async."""

import hashlib
import os
from contextlib import asynccontextmanager
from functools import lru_cache

from fastapi import BackgroundTasks, Depends, FastAPI, Response
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.adapters.base import send_request
from src.classifier.model import PromptComplexityClassifier
from src.config import (
    MODEL_REGISTRY,
    ModelConfig,
    Provider,
    QualityTier,
    get_tier3_baseline_config,
)
from src.db import database
from src.engine.verifier import QualityVerifier


class ChatCompletionRequest(BaseModel):
    prompt: str
    mock: bool = True
    preferred_provider: str | None = None


class ChatCompletionResponse(BaseModel):
    id: str
    response_text: str
    routed_tier: int
    routed_model: str
    latency_ms: float
    cost_usd: float
    savings_usd: float
    verification_status: str


@asynccontextmanager
async def lifespan(app: FastAPI):
    db_path = os.environ.get("AUTOPILOT_DB_PATH", "data/autopilot.db")
    await database.init_db(db_path)
    yield


app = FastAPI(title="LLM Cost Autopilot", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_verifier = QualityVerifier()


@lru_cache(maxsize=1)
def _load_classifier() -> PromptComplexityClassifier:
    path = os.environ.get("AUTOPILOT_MODEL_PATH", "models/classifier.joblib")
    return PromptComplexityClassifier(path=path)


def get_classifier() -> PromptComplexityClassifier:
    return _load_classifier()


def _select_model(tier: QualityTier, preferred_provider: str | None, mock: bool) -> ModelConfig:
    candidates = [cfg for cfg in MODEL_REGISTRY.values() if cfg.quality_tier == tier]

    if preferred_provider:
        try:
            wanted = Provider(preferred_provider)
        except ValueError:
            wanted = None
        if wanted is not None:
            matched = [cfg for cfg in candidates if cfg.provider == wanted]
            if matched:
                return matched[0]

    default_provider = Provider.MOCK if mock else Provider.ANTHROPIC
    matched = [cfg for cfg in candidates if cfg.provider == default_provider]
    return matched[0] if matched else candidates[0]


def _estimate_cost(input_tokens: int, output_tokens: int, cfg: ModelConfig) -> float:
    return (input_tokens / 1000) * cfg.cost_per_1k_input_tokens + (
        output_tokens / 1000
    ) * cfg.cost_per_1k_output_tokens


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    request: ChatCompletionRequest,
    response: Response,
    background_tasks: BackgroundTasks,
    classifier: PromptComplexityClassifier = Depends(get_classifier),
) -> ChatCompletionResponse:
    tier, confidence = classifier.predict_with_confidence(request.prompt)
    model_cfg = _select_model(tier, request.preferred_provider, request.mock)
    llm_response = await send_request(request.prompt, model_cfg, mock=request.mock)

    baseline_cfg = get_tier3_baseline_config(request.mock)
    baseline_cost = _estimate_cost(llm_response.input_tokens, llm_response.output_tokens, baseline_cfg)
    savings = baseline_cost - llm_response.cost_usd

    record = {
        "prompt_text": request.prompt,
        "prompt_hash": hashlib.sha256(request.prompt.encode()).hexdigest(),
        "predicted_tier": int(tier),
        "confidence": confidence,
        "routed_model_id": model_cfg.model_id,
        "cost_usd": llm_response.cost_usd,
        "baseline_cost_usd": baseline_cost,
        "savings_usd": savings,
        "latency_ms": float(llm_response.latency_ms),
    }
    record_id = await database.save_routing_record(record)

    background_tasks.add_task(
        _verifier.verify_response, record_id, request.prompt, llm_response, tier, request.mock
    )

    response.headers["X-Autopilot-Tier"] = str(int(tier))
    response.headers["X-Autopilot-Cost-Saved"] = f"{savings:.6f}"

    return ChatCompletionResponse(
        id=record_id,
        response_text=llm_response.output_text,
        routed_tier=int(tier),
        routed_model=model_cfg.model_id,
        latency_ms=float(llm_response.latency_ms),
        cost_usd=llm_response.cost_usd,
        savings_usd=savings,
        verification_status="pending",
    )


@app.get("/v1/stats")
async def stats() -> dict[str, float]:
    return await database.get_stats()


@app.get("/v1/models")
async def models() -> list[dict]:
    return [
        {
            "name": name,
            "provider": cfg.provider.value,
            "model_id": cfg.model_id,
            "quality_tier": int(cfg.quality_tier),
            "cost_per_1k_input_tokens": cfg.cost_per_1k_input_tokens,
            "cost_per_1k_output_tokens": cfg.cost_per_1k_output_tokens,
        }
        for name, cfg in MODEL_REGISTRY.items()
    ]


@app.get("/v1/records")
async def records(limit: int = 50) -> list[dict]:
    return await database.get_recent_records(limit)
