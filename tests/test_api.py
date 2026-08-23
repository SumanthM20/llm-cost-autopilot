import pytest
from fastapi.testclient import TestClient

from src.api.main import app, get_classifier
from src.classifier.model import PromptComplexityClassifier
from src.config import MODEL_REGISTRY


@pytest.fixture(scope="module")
def trained_classifier() -> PromptComplexityClassifier:
    clf = PromptComplexityClassifier.__new__(PromptComplexityClassifier)
    clf.pipeline = None
    clf.metrics = clf.train()
    return clf


@pytest.fixture
def client(tmp_path, monkeypatch, trained_classifier):
    db_path = str(tmp_path / "api_test.db")
    monkeypatch.setenv("AUTOPILOT_DB_PATH", db_path)

    app.dependency_overrides[get_classifier] = lambda: trained_classifier

    with TestClient(app) as test_client:
        yield test_client

    app.dependency_overrides.clear()


def test_chat_completions_full_flow(client):
    resp = client.post(
        "/v1/chat/completions",
        json={"prompt": "What is the capital of France?", "mock": True},
    )

    assert resp.status_code == 200
    body = resp.json()
    assert body["routed_tier"] in (1, 2, 3)
    assert body["routed_model"] in {cfg.model_id for cfg in MODEL_REGISTRY.values()}
    assert body["cost_usd"] >= 0
    assert body["latency_ms"] > 0
    assert body["verification_status"] == "pending"
    assert resp.headers["X-Autopilot-Tier"] == str(body["routed_tier"])
    assert resp.headers["X-Autopilot-Cost-Saved"] == f"{body['savings_usd']:.6f}"


def test_tier1_prompt_routes_cheap_tier3_prompt_routes_expensive(client):
    cheap = client.post(
        "/v1/chat/completions",
        json={"prompt": "Translate 'good morning' into Spanish.", "mock": True},
    ).json()
    assert cheap["routed_tier"] == 1
    assert cheap["savings_usd"] > 0

    complex_body = client.post(
        "/v1/chat/completions",
        json={
            "prompt": (
                "Design a fault-tolerant distributed architecture for a global "
                "payment system with strict consistency guarantees across regions."
            ),
            "mock": True,
        },
    ).json()
    assert complex_body["routed_tier"] == 3
    assert complex_body["savings_usd"] == pytest.approx(0.0, abs=1e-9)


def test_background_verification_updates_database(client):
    resp = client.post(
        "/v1/chat/completions",
        json={"prompt": "Translate 'hello' into Spanish.", "mock": True},
    )
    record_id = resp.json()["id"]

    records = client.get("/v1/records").json()
    match = next(r for r in records if r["id"] == record_id)

    assert match["verification_status"] in ("passed", "failed")
    assert match["verified_score"] is not None


def test_stats_endpoint_computes_cumulative_savings(client):
    client.post("/v1/chat/completions", json={"prompt": "What is the capital of Italy?", "mock": True})
    client.post(
        "/v1/chat/completions", json={"prompt": "Translate 'thanks' into French.", "mock": True}
    )

    stats = client.get("/v1/stats").json()

    assert stats["total_requests"] == 2
    assert stats["total_baseline_cost_usd"] >= stats["total_cost_usd"]
    assert stats["total_savings_usd"] == pytest.approx(
        stats["total_baseline_cost_usd"] - stats["total_cost_usd"]
    )
    if stats["total_baseline_cost_usd"] > 0:
        expected_pct = (stats["total_savings_usd"] / stats["total_baseline_cost_usd"]) * 100
        assert stats["savings_percent"] == pytest.approx(expected_pct)


def test_models_endpoint_lists_registry(client):
    resp = client.get("/v1/models")
    data = resp.json()
    assert len(data) == len(MODEL_REGISTRY)
    assert {"name", "provider", "model_id", "quality_tier"} <= data[0].keys()
