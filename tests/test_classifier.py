import os
import time

import pytest

from src.classifier.features import extract_features
from src.classifier.model import PromptComplexityClassifier
from src.config import QualityTier


@pytest.fixture(scope="module")
def classifier() -> PromptComplexityClassifier:
    clf = PromptComplexityClassifier.__new__(PromptComplexityClassifier)
    clf.pipeline = None
    clf.metrics = clf.train()
    return clf


# --- Feature extraction edge cases -----------------------------------------


def test_extract_features_empty_string():
    feats = extract_features("")
    assert feats["char_count"] == 0
    assert feats["token_count"] == 0
    assert feats["constraint_markers"] == 0
    assert feats["reasoning_markers"] == 0
    assert feats["extraction_markers"] == 0
    assert feats["code_markers"] == 0
    assert feats["question_marks"] == 0


def test_extract_features_code_snippet():
    prompt = "```python\ndef foo():\n    import os\n    class Bar: pass\n```"
    feats = extract_features(prompt)
    assert feats["code_markers"] >= 4  # def, import, class, backtick pair


def test_extract_features_very_long_prompt():
    prompt = "explain why " * 2000
    feats = extract_features(prompt)
    assert feats["char_count"] == len(prompt)
    assert feats["token_count"] > 1000
    assert feats["reasoning_markers"] > 0


def test_extract_features_question_marks():
    feats = extract_features("Why? How? What now?")
    assert feats["question_marks"] == 3


def test_extract_features_constraint_and_extraction_markers():
    prompt = (
        "You must only return valid JSON matching this schema, in strict format. "
        "Extract the table as CSV."
    )
    feats = extract_features(prompt)
    assert feats["constraint_markers"] >= 5  # must, only, json, schema, strict, format
    assert feats["extraction_markers"] >= 2  # extract, table, csv


def test_extract_features_no_word_boundary_false_positives():
    feats = extract_features("I classify things and define functions in my classroom.")
    assert feats["code_markers"] == 0  # "class"/"def" must not match inside longer words


# --- Model training, latency, consistency -----------------------------------


def test_training_accuracy_exceeds_80_percent(classifier: PromptComplexityClassifier):
    assert classifier.metrics["accuracy"] > 0.8
    assert classifier.metrics["macro_f1"] > 0.8


def test_inference_latency_under_10ms(classifier: PromptComplexityClassifier):
    classifier.predict("What is the capital of Germany?")  # warm up

    durations = []
    for _ in range(20):
        start = time.perf_counter()
        classifier.predict("What is the capital of Germany?")
        durations.append(time.perf_counter() - start)

    avg_ms = (sum(durations) / len(durations)) * 1000
    assert avg_ms < 10


def test_prediction_consistency_tier1(classifier: PromptComplexityClassifier):
    tier = classifier.predict("Translate 'hello' into Spanish.")
    assert tier == QualityTier.TIER_1


def test_prediction_consistency_tier2(classifier: PromptComplexityClassifier):
    tier = classifier.predict("Write a Python function that checks if a list is sorted.")
    assert tier == QualityTier.TIER_2


def test_prediction_consistency_tier3(classifier: PromptComplexityClassifier):
    tier = classifier.predict(
        "Design a fault-tolerant distributed architecture for a global order "
        "processing system with strict consistency guarantees across regions."
    )
    assert tier == QualityTier.TIER_3


def test_predict_with_confidence_returns_valid_tuple(classifier: PromptComplexityClassifier):
    tier, confidence = classifier.predict_with_confidence("What is the capital of Italy?")
    assert isinstance(tier, QualityTier)
    assert 0.0 <= confidence <= 1.0


def test_self_training_fallback_on_missing_file(tmp_path):
    path = str(tmp_path / "classifier.joblib")
    clf = PromptComplexityClassifier(path=path)

    assert clf.pipeline is not None
    assert os.path.exists(path)
    assert "accuracy" in clf.metrics
