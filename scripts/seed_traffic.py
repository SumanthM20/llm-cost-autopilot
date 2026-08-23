"""Synthetic traffic load generator — seeds data/autopilot.db with realistic routing history."""

import argparse
import asyncio
import hashlib
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.adapters.base import send_request  # noqa: E402
from src.api.main import _estimate_cost, _select_model  # noqa: E402
from src.classifier.dataset import TIER1, TIER2, TIER3  # noqa: E402
from src.classifier.model import PromptComplexityClassifier  # noqa: E402
from src.config import get_tier3_baseline_config  # noqa: E402
from src.db import database  # noqa: E402
from src.engine.verifier import QualityVerifier  # noqa: E402

PROMPT_POOLS = [TIER1, TIER2, TIER3]
# Realistic traffic shape: most requests are simple/moderate, complex work is rarer.
# Tier 3 pricing dominates blended cost, so this mix is what keeps demo savings in
# the ~50-70% range the seeded data is meant to demonstrate.
TIER_WEIGHTS = [0.55, 0.35, 0.10]


async def seed(n: int, db_path: str = "data/autopilot.db") -> dict:
    await database.init_db(db_path)
    classifier = PromptComplexityClassifier()
    verifier = QualityVerifier()

    start = time.perf_counter()
    total_cost = 0.0
    total_baseline = 0.0
    escalated_count = 0

    for _ in range(n):
        pool = random.choices(PROMPT_POOLS, weights=TIER_WEIGHTS, k=1)[0]
        prompt = random.choice(pool)

        tier, confidence = classifier.predict_with_confidence(prompt)
        model_cfg = _select_model(tier, None, True)
        llm_response = await send_request(prompt, model_cfg, mock=True)

        baseline_cfg = get_tier3_baseline_config(True)
        baseline_cost = _estimate_cost(
            llm_response.input_tokens, llm_response.output_tokens, baseline_cfg
        )
        savings = baseline_cost - llm_response.cost_usd

        record = {
            "prompt_text": prompt,
            "prompt_hash": hashlib.sha256(prompt.encode()).hexdigest(),
            "predicted_tier": int(tier),
            "confidence": confidence,
            "routed_model_id": model_cfg.model_id,
            "cost_usd": llm_response.cost_usd,
            "baseline_cost_usd": baseline_cost,
            "savings_usd": savings,
            "latency_ms": float(llm_response.latency_ms),
        }
        record_id = await database.save_routing_record(record)
        _, escalated = await verifier.verify_response(record_id, prompt, llm_response, tier, mock=True)

        total_cost += llm_response.cost_usd
        total_baseline += baseline_cost
        if escalated:
            escalated_count += 1

    elapsed = time.perf_counter() - start
    total_savings = total_baseline - total_cost

    return {
        "requests": n,
        "elapsed_seconds": elapsed,
        "total_cost_usd": total_cost,
        "total_baseline_cost_usd": total_baseline,
        "total_savings_usd": total_savings,
        "savings_percent": (total_savings / total_baseline * 100) if total_baseline > 0 else 0.0,
        "escalation_rate_percent": (escalated_count / n * 100) if n > 0 else 0.0,
    }


def print_summary(summary: dict) -> None:
    print("=" * 52)
    print("LLM Cost Autopilot — Traffic Seed Summary")
    print("=" * 52)
    print(f"{'Requests sent':<30}{summary['requests']}")
    print(f"{'Elapsed time (s)':<30}{summary['elapsed_seconds']:.2f}")
    print(f"{'Total actual cost ($)':<30}{summary['total_cost_usd']:.4f}")
    print(f"{'Total baseline cost ($)':<30}{summary['total_baseline_cost_usd']:.4f}")
    print(f"{'Total savings ($)':<30}{summary['total_savings_usd']:.4f}")
    print(f"{'Savings percent':<30}{summary['savings_percent']:.1f}%")
    print(f"{'Escalation rate':<30}{summary['escalation_rate_percent']:.1f}%")
    print("=" * 52)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed synthetic traffic into the autopilot DB")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--db-path", type=str, default="data/autopilot.db")
    args = parser.parse_args()

    summary = asyncio.run(seed(args.requests, args.db_path))
    print_summary(summary)


if __name__ == "__main__":
    main()
