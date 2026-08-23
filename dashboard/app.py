"""Streamlit dashboard — reads routing_records directly via sync sqlite3."""

import os
import sqlite3

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

DEFAULT_DB_PATH = "data/autopilot.db"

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


def get_db_path() -> str:
    return os.environ.get("AUTOPILOT_DB_PATH", DEFAULT_DB_PATH)


def load_records(db_path: str) -> pd.DataFrame:
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.execute(_SCHEMA)
        return pd.read_sql_query("SELECT * FROM routing_records ORDER BY timestamp DESC", conn)
    finally:
        conn.close()


def compute_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {
            "total_requests": 0,
            "total_cost_usd": 0.0,
            "total_baseline_cost_usd": 0.0,
            "total_savings_usd": 0.0,
            "savings_percent": 0.0,
            "escalation_rate": 0.0,
            "average_latency_ms": 0.0,
        }

    total_requests = int(len(df))
    total_cost = float(df["cost_usd"].sum())
    total_baseline_cost = float(df["baseline_cost_usd"].sum())
    total_savings = float(df["savings_usd"].sum())
    savings_percent = (total_savings / total_baseline_cost * 100) if total_baseline_cost > 0 else 0.0
    escalation_rate = float(df["escalated"].sum()) / total_requests

    return {
        "total_requests": total_requests,
        "total_cost_usd": total_cost,
        "total_baseline_cost_usd": total_baseline_cost,
        "total_savings_usd": total_savings,
        "savings_percent": savings_percent,
        "escalation_rate": escalation_rate,
        "average_latency_ms": float(df["latency_ms"].mean()),
    }


def build_cumulative_cost_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return fig
    ordered = df.sort_values("timestamp")
    fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["cost_usd"].cumsum(),
            mode="lines",
            name="Actual Routed Cost",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=ordered["timestamp"],
            y=ordered["baseline_cost_usd"].cumsum(),
            mode="lines",
            name="Baseline Frontier-Only (GPT-4o) Cost",
        )
    )
    fig.update_layout(
        title="Cumulative Cost Trajectory", xaxis_title="Time", yaxis_title="Cumulative Cost ($)"
    )
    return fig


def build_tier_breakdown_figure(df: pd.DataFrame) -> go.Figure:
    if df.empty:
        return go.Figure()
    counts = df["predicted_tier"].value_counts().sort_index()
    fig = go.Figure(
        data=[go.Pie(labels=[f"Tier {t}" for t in counts.index], values=counts.values, hole=0.5)]
    )
    fig.update_layout(title="Routing Breakdown by Quality Tier")
    return fig


def build_cost_per_tier_figure(df: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    if df.empty:
        return fig
    grouped = df.groupby("predicted_tier")[["cost_usd", "baseline_cost_usd"]].sum().reset_index()
    labels = [f"Tier {t}" for t in grouped["predicted_tier"]]
    fig.add_trace(go.Bar(x=labels, y=grouped["cost_usd"], name="Actual Cost"))
    fig.add_trace(go.Bar(x=labels, y=grouped["baseline_cost_usd"], name="Baseline Cost"))
    fig.update_layout(title="Cost per Tier vs Baseline", barmode="group", yaxis_title="Cost ($)")
    return fig


def build_audit_table(
    df: pd.DataFrame, tiers: list[int] | None = None, limit: int = 50
) -> pd.DataFrame:
    if df.empty:
        return df
    filtered = df if not tiers else df[df["predicted_tier"].isin(tiers)]
    audit = filtered.head(limit).copy()
    audit["prompt_snippet"] = audit["prompt_text"].str.slice(0, 80)
    audit["escalation_flag"] = audit["escalated"].map({1: "Yes", 0: "No"})
    return audit[
        [
            "timestamp",
            "prompt_snippet",
            "predicted_tier",
            "routed_model_id",
            "latency_ms",
            "cost_usd",
            "verified_score",
            "escalation_flag",
        ]
    ].rename(
        columns={
            "timestamp": "Timestamp",
            "prompt_snippet": "Prompt",
            "predicted_tier": "Predicted Tier",
            "routed_model_id": "Routed Model",
            "latency_ms": "Latency (ms)",
            "cost_usd": "Cost ($)",
            "verified_score": "Quality Score",
            "escalation_flag": "Escalated",
        }
    )


def main() -> None:
    st.set_page_config(page_title="LLM Cost Autopilot", layout="wide")
    st.title("LLM Cost Autopilot — Intelligent Routing & Quality Gate")

    if st.button("Refresh"):
        st.rerun()

    df = load_records(get_db_path())

    if df.empty:
        st.info("No traffic yet. Run `python scripts/seed_traffic.py` to generate data.")
        return

    stats = compute_stats(df)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Cost Saved", f"${stats['total_savings_usd']:.4f}")
    col2.metric("Cost Reduction", f"{stats['savings_percent']:.1f}% Saved")
    col3.metric("Total Requests Processed", f"{stats['total_requests']}")
    col4.metric("Routing Escalation Rate", f"{stats['escalation_rate'] * 100:.1f}%")

    st.plotly_chart(build_cumulative_cost_figure(df), width="stretch")

    chart_col1, chart_col2 = st.columns(2)
    chart_col1.plotly_chart(build_tier_breakdown_figure(df), width="stretch")
    chart_col2.plotly_chart(build_cost_per_tier_figure(df), width="stretch")

    st.subheader("Recent Requests")
    tier_filter = st.multiselect("Filter by tier", options=[1, 2, 3], default=[1, 2, 3])
    st.dataframe(build_audit_table(df, tiers=tier_filter), width="stretch")


if __name__ == "__main__":
    main()
