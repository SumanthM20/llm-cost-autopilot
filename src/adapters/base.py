"""Unified async adapter interface: send_request() -> LLMResponse.

Phase 1 only implements the deterministic mock path (used whenever mock=True
or the provider's API key env var is absent). Live provider calls are not
wired up yet.
"""

import os

from pydantic import BaseModel

from src.config import ModelConfig, Provider, QualityTier


class LLMResponse(BaseModel):
    output_text: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    cost_usd: float
    model_id: str
    tier: QualityTier


def _has_api_key(provider: Provider) -> bool:
    if provider == Provider.OPENAI:
        return bool(os.environ.get("OPENAI_API_KEY"))
    if provider == Provider.ANTHROPIC:
        return bool(os.environ.get("ANTHROPIC_API_KEY"))
    return False  # MOCK and OLLAMA never require a cloud key


def _calc_cost(input_tokens: int, output_tokens: int, model_config: ModelConfig) -> float:
    return (
        (input_tokens / 1000) * model_config.cost_per_1k_input_tokens
        + (output_tokens / 1000) * model_config.cost_per_1k_output_tokens
    )


def _mock_response(prompt: str, model_config: ModelConfig) -> LLMResponse:
    word_count = len(prompt.split()) or 1
    input_tokens = max(1, round(word_count * 1.3))
    output_tokens = max(5, input_tokens * int(model_config.quality_tier))
    output_text = (
        f"[mock:{model_config.model_id}] tier-{int(model_config.quality_tier)} "
        f"response ({output_tokens} tokens) to: {prompt[:60]!r}"
    )
    return LLMResponse(
        output_text=output_text,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=model_config.average_latency_ms,
        cost_usd=_calc_cost(input_tokens, output_tokens, model_config),
        model_id=model_config.model_id,
        tier=model_config.quality_tier,
    )


async def send_request(prompt: str, model_config: ModelConfig, mock: bool = True) -> LLMResponse:
    if mock or not _has_api_key(model_config.provider):
        return _mock_response(prompt, model_config)
    raise NotImplementedError(
        f"Live calls to provider {model_config.provider} are not implemented in Phase 1"
    )
