"""
Training script for the support ticket intent classifier.

Trains on the Bitext Customer Support dataset (26,872 labelled customer messages,
11 categories; CDLA-Sharing-1.0):
https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset

The CSV is downloaded to data/bitext/ on first run. Before splitting, template
placeholders such as {{Order Number}} are normalised to match real ticket text, and
duplicate messages are removed so no example appears in both train and test.
Evaluates on a stratified 80/20 split plus 5-fold cross-validation and saves
models/intent_model.joblib.
"""

import csv
import re
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from triage.classifier import DEFAULT_MODEL_PATH, build_pipeline, save_model
from triage.preprocess import clean

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "bitext" / "bitext_customer_support.csv"
DATA_URL = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv"
)

# Placeholders that stand for numbers become a number, so clean() maps them to <num>
# exactly as it does for real order/invoice numbers; the rest are dropped.
NUMERIC_PLACEHOLDERS = {"order number", "invoice number", "refund amount"}
PLACEHOLDER_RE = re.compile(r"\{\{\s*([^}]+?)\s*\}\}")


def fill_placeholders(text: str) -> str:
    """Replace Bitext {{...}} template slots with text resembling a real ticket."""

    def _sub(match: re.Match) -> str:
        return " 12345 " if match.group(1).lower() in NUMERIC_PLACEHOLDERS else " "

    return PLACEHOLDER_RE.sub(_sub, text)


def ensure_dataset(csv_path: Path = DATA_PATH) -> Path:
    """Download the Bitext CSV if it is not already present."""
    if not csv_path.exists():
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading Bitext dataset to {csv_path} ...")
        urllib.request.urlretrieve(DATA_URL, csv_path)
    return csv_path


def load_dataset(csv_path: Path = DATA_PATH) -> tuple[list[str], list[str]]:
    """Read Bitext messages and category labels, cleaned and de-duplicated.

    Duplicates are detected on the cleaned text; a message seen under two different
    categories is dropped entirely as ambiguous.
    """
    ensure_dataset(csv_path)
    labels_by_text: dict[str, set[str]] = {}
    order: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            text = clean(fill_placeholders(row["instruction"]))
            if not text:
                continue
            label = row["category"].strip().lower()
            if text not in labels_by_text:
                labels_by_text[text] = set()
                order.append(text)
            labels_by_text[text].add(label)

    texts = [t for t in order if len(labels_by_text[t]) == 1]
    labels = [next(iter(labels_by_text[t])) for t in texts]
    return texts, labels


def main() -> None:
    texts, labels = load_dataset()
    counts = Counter(labels)
    print(f"Loaded {len(texts)} unique examples across {len(counts)} categories:")
    for label, count in sorted(counts.items()):
        print(f"  {label:<13} {count}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_macro_f1 = float(f1_score(y_test, y_pred, average="macro"))

    print(f"\nTest Accuracy (80/20 split): {test_acc:.4f}")
    print(f"Test Macro F1 (80/20 split): {test_macro_f1:.4f}\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred, digits=4))

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(
        build_pipeline(), texts, labels, cv=cv, scoring="f1_macro", n_jobs=-1
    )
    cv_macro_f1 = float(np.mean(cv_scores))
    print(f"5-Fold CV Macro F1: {cv_macro_f1:.4f} (std={np.std(cv_scores):.4f})")

    # Save the model fitted on the 80% split, so evaluate.py's held-out 20% stays unseen.
    saved_path = save_model(
        pipeline,
        metrics={
            "dataset": "bitext-customer-support (27K, de-duplicated)",
            "n_examples": len(texts),
            "test_accuracy": round(test_acc, 4),
            "macro_f1": round(test_macro_f1, 4),
            "cv_macro_f1": round(cv_macro_f1, 4),
        },
        model_path=DEFAULT_MODEL_PATH,
    )
    print(f"\nSaved trained model to {saved_path}")


if __name__ == "__main__":
    main()
