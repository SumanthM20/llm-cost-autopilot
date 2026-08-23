"""Hand-crafted numeric features for prompt complexity classification."""

import re

CONSTRAINT_KEYWORDS = ["must", "only", "json", "format", "schema", "regex", "strict", "limit"]
REASONING_KEYWORDS = [
    "explain",
    "why",
    "analyze",
    "compare",
    "prove",
    "step-by-step",
    "calculate",
    "derive",
    "optimize",
]
EXTRACTION_KEYWORDS = ["extract", "table", "csv", "entities", "summarize", "reformat", "convert"]
CODE_KEYWORDS = ["def", "class", "function", "import", "sql", "select"]


def _count_keyword_hits(text_lower: str, keywords: list[str]) -> int:
    total = 0
    for kw in keywords:
        pattern = r"\b" + re.escape(kw) + r"\b"
        total += len(re.findall(pattern, text_lower))
    return total


def extract_features(prompt: str) -> dict[str, float | int]:
    text = prompt or ""
    lower = text.lower()
    word_count = len(text.split())

    return {
        "token_count": round(word_count * 1.3),
        "char_count": len(text),
        "constraint_markers": _count_keyword_hits(lower, CONSTRAINT_KEYWORDS),
        "reasoning_markers": _count_keyword_hits(lower, REASONING_KEYWORDS),
        "extraction_markers": _count_keyword_hits(lower, EXTRACTION_KEYWORDS),
        "code_markers": _count_keyword_hits(lower, CODE_KEYWORDS) + lower.count("```"),
        "question_marks": text.count("?"),
    }
