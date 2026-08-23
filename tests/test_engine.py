from src.adapters.base import LLMResponse, send_request
from src.config import MODEL_REGISTRY, QualityTier
from src.db import database
from src.engine.verifier import QualityVerifier


def _base_record(tier: int) -> dict:
    return {
        "prompt_text": "placeholder",
        "prompt_hash": "hash",
        "predicted_tier": tier,
        "confidence": 0.9,
        "routed_model_id": f"mock-tier{tier}",
        "cost_usd": 0.001,
        "baseline_cost_usd": 0.001,
        "savings_usd": 0.0,
        "latency_ms": 100.0,
    }


async def _record_by_id(record_id: str) -> dict:
    records = await database.get_recent_records(limit=20)
    return next(r for r in records if r["id"] == record_id)


async def test_verify_response_tier3_auto_passes(tmp_path):
    await database.init_db(str(tmp_path / "t3.db"))
    record_id = await database.save_routing_record(_base_record(3))

    response = LLMResponse(
        output_text="answer",
        input_tokens=10,
        output_tokens=10,
        latency_ms=100,
        cost_usd=0.01,
        model_id="mock-tier3",
        tier=QualityTier.TIER_3,
    )
    verifier = QualityVerifier()
    score, escalated = await verifier.verify_response(
        record_id, "complex prompt", response, QualityTier.TIER_3, mock=True
    )

    assert score == 5.0
    assert escalated is False
    updated = await _record_by_id(record_id)
    assert updated["verification_status"] == "passed"
    assert updated["verified_score"] == 5.0
    assert updated["escalated"] == 0


async def test_verify_response_escalates_on_poor_match(tmp_path):
    await database.init_db(str(tmp_path / "t1.db"))
    record_id = await database.save_routing_record(_base_record(1))

    poor_response = LLMResponse(
        output_text="",
        input_tokens=1,
        output_tokens=5,
        latency_ms=50,
        cost_usd=0.0001,
        model_id="mock-tier1",
        tier=QualityTier.TIER_1,
    )
    verifier = QualityVerifier()
    score, escalated = await verifier.verify_response(
        record_id,
        "Explain why the sky is blue using physics principles.",
        poor_response,
        QualityTier.TIER_1,
        mock=True,
    )

    assert score < 3.5
    assert escalated is True
    updated = await _record_by_id(record_id)
    assert updated["verification_status"] == "failed"
    assert updated["escalated"] == 1


async def test_verify_response_passes_on_good_match(tmp_path):
    await database.init_db(str(tmp_path / "t1b.db"))
    record_id = await database.save_routing_record(_base_record(1))

    prompt = "Translate 'hello' into Spanish."
    resp = await send_request(prompt, MODEL_REGISTRY["mock-tier1"], mock=True)

    verifier = QualityVerifier()
    score, escalated = await verifier.verify_response(
        record_id, prompt, resp, QualityTier.TIER_1, mock=True
    )

    assert score >= 3.5
    assert escalated is False
    updated = await _record_by_id(record_id)
    assert updated["verification_status"] == "passed"
