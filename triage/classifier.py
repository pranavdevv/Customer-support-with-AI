"""
Intent classification module using TF-IDF (unigrams + bigrams) and Logistic Regression.
Handles training, saving/loading the joblib bundle, predicting intent with confidence,
and extracting top weighted n-grams per intent for model explainability.
"""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from triage.preprocess import clean

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = BASE_DIR / "models" / "intent_model.joblib"
LOW_CONFIDENCE_THRESHOLD = 0.45

_cached_bundle: dict[str, Any] | None = None


def build_pipeline() -> Pipeline:
    """Create the TF-IDF + Logistic Regression classification pipeline."""
    return Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=1,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=42,
                ),
            ),
        ]
    )


def save_model(
    pipeline: Pipeline,
    metrics: dict[str, float] | None = None,
    model_path: Path | str = DEFAULT_MODEL_PATH,
) -> Path:
    """Persist the trained pipeline and evaluation metrics with joblib."""
    global _cached_bundle
    path = Path(model_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "pipeline": pipeline,
        "metrics": metrics or {},
    }
    joblib.dump(bundle, path)
    _cached_bundle = bundle
    return path


def load_model(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load the saved model bundle from disk (cached in memory after first load)."""
    global _cached_bundle
    if _cached_bundle is not None:
        return _cached_bundle

    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Intent model not found at {path}. Run `python train.py` first."
        )

    loaded = joblib.load(path)
    if isinstance(loaded, Pipeline):
        _cached_bundle = {"pipeline": loaded, "metrics": {}}
    else:
        _cached_bundle = loaded
    return _cached_bundle


def predict(text: str, model_path: Path | str = DEFAULT_MODEL_PATH) -> tuple[str, float]:
    """Return (predicted_intent, confidence) for raw ticket text."""
    bundle = load_model(model_path)
    pipeline: Pipeline = bundle["pipeline"]
    cleaned = clean(text)
    probs = pipeline.predict_proba([cleaned])[0]
    best_idx = int(np.argmax(probs))
    intent = str(pipeline.classes_[best_idx])
    confidence = float(probs[best_idx])
    return intent, round(confidence, 4)


def classify_ticket(
    text: str, model_path: Path | str = DEFAULT_MODEL_PATH
) -> dict[str, Any]:
    """Predict intent, confidence, and low-confidence review flag."""
    intent, confidence = predict(text, model_path=model_path)
    return {
        "intent": intent,
        "confidence": confidence,
        "needs_review": confidence < LOW_CONFIDENCE_THRESHOLD,
    }


def top_terms(
    intent: str, n: int = 10, model_path: Path | str = DEFAULT_MODEL_PATH
) -> list[str]:
    """Return the top n highest-weight n-grams for a given intent class."""
    bundle = load_model(model_path)
    pipeline: Pipeline = bundle["pipeline"]
    vectorizer: TfidfVectorizer = pipeline.named_steps["tfidf"]
    clf: LogisticRegression = pipeline.named_steps["clf"]

    classes = list(clf.classes_)
    if intent not in classes:
        raise ValueError(f"Unknown intent '{intent}'. Valid intents: {classes}")

    class_idx = classes.index(intent)
    feature_names = vectorizer.get_feature_names_out()
    weights = clf.coef_[class_idx]
    top_indices = np.argsort(weights)[::-1][:n]
    return [str(feature_names[i]) for i in top_indices]


def get_model_info(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Return saved evaluation metrics and top explanatory terms per intent."""
    bundle = load_model(model_path)
    pipeline: Pipeline = bundle["pipeline"]
    metrics = bundle.get("metrics", {})
    classes = [str(c) for c in pipeline.classes_]
    return {
        "test_accuracy": metrics.get("test_accuracy"),
        "macro_f1": metrics.get("macro_f1"),
        "cv_macro_f1": metrics.get("cv_macro_f1"),
        "confidence_threshold": LOW_CONFIDENCE_THRESHOLD,
        "top_terms": {intent: top_terms(intent, n=10, model_path=model_path) for intent in classes},
    }
