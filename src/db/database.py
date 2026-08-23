"""Async SQLite persistence for routing records (aiosqlite, connection-per-call)."""

import os
import uuid
from datetime import datetime, timezone
from typing import Any

import aiosqlite

_DB_PATH: str | None = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS routing_records (
    id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    prompt_text TEXT NOT NULL,
    prompt_hash TEXT NOT NULL,
    predicted_tier INTEGER NOT NULL,
    confidence REAL NOT NULL,
    routed_model_id TEXT NOT NULL,
    cost_usd REAL NOT NULL,
    baseline_cost_usd REAL NOT NULL,
    savings_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    verified_score REAL,
    escalated INTEGER NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'pending'
)
"""


async def init_db(db_path: str = "data/autopilot.db") -> None:
    global _DB_PATH
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(_SCHEMA)
        await conn.commit()
    _DB_PATH = db_path


def _require_db_path() -> str:
    if _DB_PATH is None:
        raise RuntimeError("Database not initialized; call init_db() first")
    return _DB_PATH


async def save_routing_record(record: dict[str, Any]) -> str:
    db_path = _require_db_path()
    record_id = record.get("id") or str(uuid.uuid4())
    timestamp = record.get("timestamp") or datetime.now(timezone.utc).isoformat()

    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            """
            INSERT INTO routing_records (
                id, timestamp, prompt_text, prompt_hash, predicted_tier, confidence,
                routed_model_id, cost_usd, baseline_cost_usd, savings_usd, latency_ms,
                verified_score, escalated, verification_status
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record_id,
                timestamp,
                record["prompt_text"],
                record["prompt_hash"],
                int(record["predicted_tier"]),
                float(record["confidence"]),
                record["routed_model_id"],
                float(record["cost_usd"]),
                float(record["baseline_cost_usd"]),
                float(record["savings_usd"]),
                float(record["latency_ms"]),
                record.get("verified_score"),
                int(record.get("escalated", 0)),
                record.get("verification_status", "pending"),
            ),
        )
        await conn.commit()
    return record_id


async def update_verification(
    record_id: str, verified_score: float, escalated: bool, status: str
) -> None:
    db_path = _require_db_path()
    async with aiosqlite.connect(db_path) as conn:
        await conn.execute(
            "UPDATE routing_records SET verified_score = ?, escalated = ?, "
            "verification_status = ? WHERE id = ?",
            (verified_score, int(escalated), status, record_id),
        )
        await conn.commit()


async def get_stats() -> dict[str, float]:
    db_path = _require_db_path()
    async with aiosqlite.connect(db_path) as conn:
        cursor = await conn.execute(
            """
            SELECT
                COUNT(*),
                COALESCE(SUM(cost_usd), 0),
                COALESCE(SUM(baseline_cost_usd), 0),
                COALESCE(SUM(savings_usd), 0),
                COALESCE(AVG(latency_ms), 0),
                COALESCE(SUM(escalated), 0)
            FROM routing_records
            """
        )
        row = await cursor.fetchone()

    assert row is not None
    total_requests, total_cost, total_baseline_cost, total_savings, avg_latency, escalated_count = row
    savings_percent = (total_savings / total_baseline_cost * 100) if total_baseline_cost > 0 else 0.0
    escalation_rate = (escalated_count / total_requests) if total_requests > 0 else 0.0

    return {
        "total_requests": total_requests,
        "total_cost_usd": total_cost,
        "total_baseline_cost_usd": total_baseline_cost,
        "total_savings_usd": total_savings,
        "savings_percent": savings_percent,
        "escalation_rate": escalation_rate,
        "average_latency_ms": avg_latency,
    }


async def get_recent_records(limit: int = 50) -> list[dict[str, Any]]:
    db_path = _require_db_path()
    async with aiosqlite.connect(db_path) as conn:
        conn.row_factory = aiosqlite.Row
        cursor = await conn.execute(
            "SELECT * FROM routing_records ORDER BY timestamp DESC LIMIT ?", (limit,)
        )
        rows = await cursor.fetchall()
    return [dict(row) for row in rows]
