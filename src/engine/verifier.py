"""Async quality verification: score routed responses against a Tier-3 baseline."""

import re

from src.adapters.base import LLMResponse, send_request
from src.classifier.features import extract_features
from src.config import QualityTier, get_tier3_baseline_config
from src.db import database

ESCALATION_THRESHOLD = 3.5


def _score_response(prompt: str, routed_text: str, frontier_text: str) -> float:
    prompt_keywords = set(re.findall(r"[a-zA-Z]{4,}", prompt.lower()))
    if prompt_keywords:
        retained = sum(1 for word in prompt_keywords if word in routed_text.lower())
        keyword_retention = retained / len(prompt_keywords)
    else:
        keyword_retention = 1.0

    frontier_len = len(frontier_text) or 1
    length_ratio = len(routed_text) / frontier_len
    length_score = max(0.0, 1.0 - min(abs(1.0 - length_ratio), 1.0))

    format_required = extract_features(prompt)["constraint_markers"] > 0
    format_score = 1.0
    if format_required:
        format_score = 1.0 if ("{" in routed_text or ":" in routed_text) else 0.0

    raw = keyword_retention * 0.4 + length_score * 0.3 + format_score * 0.3
    return round(1.0 + raw * 4.0, 2)


class QualityVerifier:
    async def verify_response(
        self,
        record_id: str,
        prompt: str,
        routed_response: LLMResponse,
        routed_tier: QualityTier,
        mock: bool = True,
    ) -> tuple[float, bool]:
        if routed_tier == QualityTier.TIER_3:
            score, escalated, status = 5.0, False, "passed"
        else:
            baseline_cfg = get_tier3_baseline_config(mock)
            frontier_response = await send_request(prompt, baseline_cfg, mock=mock)
            score = _score_response(prompt, routed_response.output_text, frontier_response.output_text)
            escalated = score < ESCALATION_THRESHOLD
            status = "failed" if escalated else "passed"

        await database.update_verification(record_id, score, escalated, status)
        return score, escalated
