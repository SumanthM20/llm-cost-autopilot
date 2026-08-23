import asyncio

from dashboard.app import (
    build_audit_table,
    build_cost_per_tier_figure,
    build_cumulative_cost_figure,
    build_tier_breakdown_figure,
    compute_stats,
    load_records,
)
from src.db import database


def _seed(db_path: str, n: int = 6) -> None:
    async def _run() -> None:
        await database.init_db(db_path)
        for i in range(n):
            tier = (i % 3) + 1
            await database.save_routing_record(
                {
                    "prompt_text": f"prompt {i}",
                    "prompt_hash": f"hash{i}",
                    "predicted_tier": tier,
                    "confidence": 0.8,
                    "routed_model_id": f"mock-tier{tier}",
                    "cost_usd": 0.001 * (i + 1),
                    "baseline_cost_usd": 0.01 * (i + 1),
                    "savings_usd": 0.009 * (i + 1),
                    "latency_ms": 100.0,
                    "verified_score": 4.5,
                    "escalated": 0,
                    "verification_status": "passed",
                }
            )

    asyncio.run(_run())


def test_load_records_and_stats_execute_cleanly(tmp_path):
    db_path = str(tmp_path / "dash.db")
    _seed(db_path, n=6)

    df = load_records(db_path)
    assert len(df) == 6

    stats = compute_stats(df)
    assert stats["total_requests"] == 6
    assert stats["total_cost_usd"] > 0
    assert stats["total_baseline_cost_usd"] >= stats["total_cost_usd"]
    assert stats["savings_percent"] > 0


def test_load_records_on_missing_db_returns_empty(tmp_path):
    db_path = str(tmp_path / "does_not_exist.db")
    df = load_records(db_path)
    assert df.empty

    stats = compute_stats(df)
    assert stats["total_requests"] == 0
    assert stats["savings_percent"] == 0.0


def test_figures_build_without_error(tmp_path):
    db_path = str(tmp_path / "dash2.db")
    _seed(db_path, n=5)
    df = load_records(db_path)

    fig1 = build_cumulative_cost_figure(df)
    fig2 = build_tier_breakdown_figure(df)
    fig3 = build_cost_per_tier_figure(df)
    assert len(fig1.data) == 2
    assert len(fig2.data) == 1
    assert len(fig3.data) == 2

    empty_df = load_records(str(tmp_path / "empty.db"))
    assert build_cumulative_cost_figure(empty_df).data == ()
    assert build_tier_breakdown_figure(empty_df).data == ()
    assert build_cost_per_tier_figure(empty_df).data == ()


def test_build_audit_table_filters_and_limits(tmp_path):
    db_path = str(tmp_path / "dash3.db")
    _seed(db_path, n=10)
    df = load_records(db_path)

    tier1_only = build_audit_table(df, tiers=[1], limit=50)
    assert set(tier1_only["Predicted Tier"].unique()) <= {1}

    limited = build_audit_table(df, tiers=None, limit=3)
    assert len(limited) == 3
