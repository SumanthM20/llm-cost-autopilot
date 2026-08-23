import pytest

from src.adapters import LLMResponse, send_request
from src.config import MODEL_REGISTRY, ModelConfig, Provider, QualityTier


def test_registry_entries_are_valid_model_configs():
    assert len(MODEL_REGISTRY) > 0
    for name, cfg in MODEL_REGISTRY.items():
        assert isinstance(cfg, ModelConfig), name
        assert cfg.cost_per_1k_input_tokens > 0
        assert cfg.cost_per_1k_output_tokens > 0
        assert cfg.average_latency_ms > 0
        assert cfg.quality_tier in QualityTier


def test_registry_has_all_tiers_and_providers_represented():
    tiers = {cfg.quality_tier for cfg in MODEL_REGISTRY.values()}
    assert tiers == {QualityTier.TIER_1, QualityTier.TIER_2, QualityTier.TIER_3}

    providers = {cfg.provider for cfg in MODEL_REGISTRY.values()}
    assert providers >= {Provider.OPENAI, Provider.ANTHROPIC, Provider.MOCK}


def test_registry_tier1_pricing_matches_spec():
    for name in ("claude-3-haiku", "gpt-4o-mini", "mock-tier1"):
        cfg = MODEL_REGISTRY[name]
        assert cfg.cost_per_1k_input_tokens == 0.00025
        assert cfg.cost_per_1k_output_tokens == 0.00125
        assert cfg.quality_tier == QualityTier.TIER_1


@pytest.mark.parametrize(
    "input_tokens,output_tokens,cost_in,cost_out,expected",
    [
        (1000, 1000, 0.00025, 0.00125, 0.00025 + 0.00125),
        (500, 200, 0.003, 0.015, (500 / 1000) * 0.003 + (200 / 1000) * 0.015),
        (0, 0, 0.015, 0.075, 0.0),
    ],
)
def test_cost_calculation_math(input_tokens, output_tokens, cost_in, cost_out, expected):
    cfg = ModelConfig(
        provider=Provider.MOCK,
        model_id="cost-check",
        cost_per_1k_input_tokens=cost_in,
        cost_per_1k_output_tokens=cost_out,
        average_latency_ms=10,
        quality_tier=QualityTier.TIER_1,
    )
    from src.adapters.base import _calc_cost

    assert _calc_cost(input_tokens, output_tokens, cfg) == pytest.approx(expected)


async def test_send_request_mock_returns_llm_response():
    cfg = MODEL_REGISTRY["mock-tier1"]
    result = await send_request("hello world", cfg, mock=True)

    assert isinstance(result, LLMResponse)
    assert result.model_id == cfg.model_id
    assert result.tier == QualityTier.TIER_1
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    assert result.latency_ms == cfg.average_latency_ms
    assert result.cost_usd == pytest.approx(
        (result.input_tokens / 1000) * cfg.cost_per_1k_input_tokens
        + (result.output_tokens / 1000) * cfg.cost_per_1k_output_tokens
    )


async def test_send_request_is_deterministic_for_same_prompt():
    cfg = MODEL_REGISTRY["mock-tier2"]
    first = await send_request("the same prompt every time", cfg, mock=True)
    second = await send_request("the same prompt every time", cfg, mock=True)

    assert first == second


async def test_send_request_scales_output_tokens_with_tier():
    prompt = "identical prompt text for tier comparison"
    tier1 = await send_request(prompt, MODEL_REGISTRY["mock-tier1"], mock=True)
    tier3 = await send_request(prompt, MODEL_REGISTRY["mock-tier3"], mock=True)

    assert tier1.input_tokens == tier3.input_tokens
    assert tier3.output_tokens > tier1.output_tokens


async def test_send_request_falls_back_to_mock_without_api_key(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    cfg = MODEL_REGISTRY["claude-3-haiku"]

    result = await send_request("no key present", cfg, mock=False)

    assert isinstance(result, LLMResponse)
    assert result.model_id == cfg.model_id


async def test_send_request_raises_for_live_call_with_key_and_mock_false(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-key-for-test")
    cfg = MODEL_REGISTRY["claude-3-haiku"]

    with pytest.raises(NotImplementedError):
        await send_request("trigger live path", cfg, mock=False)
