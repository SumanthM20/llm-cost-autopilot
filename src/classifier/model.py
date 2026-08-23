"""TF-IDF + hand-crafted-feature prompt complexity classifier."""

import os

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from src.classifier.dataset import DATASET
from src.classifier.features import extract_features
from src.config import QualityTier

FEATURE_ORDER = [
    "token_count",
    "char_count",
    "constraint_markers",
    "reasoning_markers",
    "extraction_markers",
    "code_markers",
    "question_marks",
]

DEFAULT_MODEL_PATH = "models/classifier.joblib"


class FeatureExtractorTransformer(BaseEstimator, TransformerMixin):
    """Wraps extract_features() so it can sit in a sklearn FeatureUnion."""

    def fit(self, X, y=None):  # noqa: N803
        return self

    def transform(self, X):  # noqa: N803
        rows = [extract_features(prompt) for prompt in X]
        return np.array([[row[key] for key in FEATURE_ORDER] for row in rows], dtype=float)


class PromptComplexityClassifier:
    def __init__(self, path: str = DEFAULT_MODEL_PATH):
        self.pipeline: Pipeline | None = None
        self.metrics: dict[str, float] = {}
        try:
            self.load(path)
        except FileNotFoundError:
            self.metrics = self.train()
            self.save(path)

    def _build_pipeline(self) -> Pipeline:
        numeric_pipeline = Pipeline(
            [
                ("extract", FeatureExtractorTransformer()),
                ("scale", StandardScaler()),
            ]
        )
        union = FeatureUnion(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1)),
                ("numeric", numeric_pipeline),
            ]
        )
        return Pipeline(
            [
                ("features", union),
                ("clf", LogisticRegression(class_weight="balanced", max_iter=1000)),
            ]
        )

    def train(self, dataset: list[tuple[str, int]] | None = None) -> dict[str, float]:
        data = dataset if dataset is not None else DATASET
        prompts = [p for p, _ in data]
        labels = [t for _, t in data]

        X_train, X_test, y_train, y_test = train_test_split(
            prompts, labels, test_size=0.2, stratify=labels, random_state=42
        )

        pipeline = self._build_pipeline()
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        self.pipeline = pipeline
        self.metrics = {
            "accuracy": float(accuracy_score(y_test, predictions)),
            "macro_f1": float(f1_score(y_test, predictions, average="macro")),
        }
        return self.metrics

    def _require_pipeline(self) -> Pipeline:
        if self.pipeline is None:
            raise RuntimeError("Classifier has no trained pipeline; call train() first")
        return self.pipeline

    def predict(self, prompt: str) -> QualityTier:
        pipeline = self._require_pipeline()
        tier_int = int(pipeline.predict([prompt])[0])
        return QualityTier(tier_int)

    def predict_with_confidence(self, prompt: str) -> tuple[QualityTier, float]:
        pipeline = self._require_pipeline()
        proba = pipeline.predict_proba([prompt])[0]
        best_idx = int(np.argmax(proba))
        tier_int = int(pipeline.classes_[best_idx])
        return QualityTier(tier_int), float(proba[best_idx])

    def save(self, path: str = DEFAULT_MODEL_PATH) -> None:
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        joblib.dump({"pipeline": self.pipeline, "metrics": self.metrics}, path)

    def load(self, path: str = DEFAULT_MODEL_PATH) -> None:
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        payload = joblib.load(path)
        self.pipeline = payload["pipeline"]
        self.metrics = payload.get("metrics", {})
