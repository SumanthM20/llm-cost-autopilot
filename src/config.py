"""Model registry: provider configs and pricing for cost-aware routing."""

from enum import Enum

from pydantic import BaseModel


class Provider(str, Enum):
    OPENAI = "openai"
    ANTHROPIC = "anthropic"
    OLLAMA = "ollama"
    MOCK = "mock"


class QualityTier(int, Enum):
    TIER_1 = 1  # simple
    TIER_2 = 2  # moderate
    TIER_3 = 3  # complex


class ModelConfig(BaseModel):
    provider: Provider
    model_id: str
    cost_per_1k_input_tokens: float
    cost_per_1k_output_tokens: float
    average_latency_ms: int
    quality_tier: QualityTier


def get_tier3_baseline_config(mock: bool = True) -> ModelConfig:
    """Canonical Tier-3 model used as the 'what if we hadn't routed' baseline."""
    return MODEL_REGISTRY["mock-tier3"] if mock else MODEL_REGISTRY["gpt-4o-tier3"]


MODEL_REGISTRY: dict[str, ModelConfig] = {
    "claude-3-haiku": ModelConfig(
        provider=Provider.ANTHROPIC,
        model_id="claude-3-haiku-20240307",
        cost_per_1k_input_tokens=0.00025,
        cost_per_1k_output_tokens=0.00125,
        average_latency_ms=600,
        quality_tier=QualityTier.TIER_1,
    ),
    "gpt-4o-mini": ModelConfig(
        provider=Provider.OPENAI,
        model_id="gpt-4o-mini",
        cost_per_1k_input_tokens=0.00025,
        cost_per_1k_output_tokens=0.00125,
        average_latency_ms=700,
        quality_tier=QualityTier.TIER_1,
    ),
    "mock-tier1": ModelConfig(
        provider=Provider.MOCK,
        model_id="mock-tier1",
        cost_per_1k_input_tokens=0.00025,
        cost_per_1k_output_tokens=0.00125,
        average_latency_ms=50,
        quality_tier=QualityTier.TIER_1,
    ),
    "claude-3-5-sonnet": ModelConfig(
        provider=Provider.ANTHROPIC,
        model_id="claude-3-5-sonnet-20241022",
        cost_per_1k_input_tokens=0.003,
        cost_per_1k_output_tokens=0.015,
        average_latency_ms=1200,
        quality_tier=QualityTier.TIER_2,
    ),
    "gpt-4o": ModelConfig(
        provider=Provider.OPENAI,
        model_id="gpt-4o",
        cost_per_1k_input_tokens=0.0025,
        cost_per_1k_output_tokens=0.01,
        average_latency_ms=1300,
        quality_tier=QualityTier.TIER_2,
    ),
    "mock-tier2": ModelConfig(
        provider=Provider.MOCK,
        model_id="mock-tier2",
        cost_per_1k_input_tokens=0.003,
        cost_per_1k_output_tokens=0.015,
        average_latency_ms=80,
        quality_tier=QualityTier.TIER_2,
    ),
    "claude-3-opus": ModelConfig(
        provider=Provider.ANTHROPIC,
        model_id="claude-3-opus-20240229",
        cost_per_1k_input_tokens=0.015,
        cost_per_1k_output_tokens=0.075,
        average_latency_ms=2500,
        quality_tier=QualityTier.TIER_3,
    ),
    "gpt-4o-tier3": ModelConfig(
        provider=Provider.OPENAI,
        model_id="gpt-4o",
        cost_per_1k_input_tokens=0.0025,
        cost_per_1k_output_tokens=0.01,
        average_latency_ms=1300,
        quality_tier=QualityTier.TIER_3,
    ),
    "mock-tier3": ModelConfig(
        provider=Provider.MOCK,
        model_id="mock-tier3",
        cost_per_1k_input_tokens=0.015,
        cost_per_1k_output_tokens=0.075,
        average_latency_ms=150,
        quality_tier=QualityTier.TIER_3,
    ),
}
