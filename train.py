"""
Training script for the support ticket intent classifier.
Loads labelled examples from data/tickets_train.csv, evaluates on a stratified
80/20 split plus 5-fold cross-validation, and saves models/intent_model.joblib.
"""

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

from triage.classifier import DEFAULT_MODEL_PATH, build_pipeline, save_model
from triage.preprocess import clean

DATA_PATH = Path(__file__).resolve().parent / "data" / "tickets_train.csv"


def load_dataset(csv_path: Path = DATA_PATH) -> tuple[list[str], list[str]]:
    """Read raw ticket texts and intent labels from CSV."""
    texts: list[str] = []
    labels: list[str] = []
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            texts.append(clean(row["text"]))
            labels.append(row["intent"].strip())
    return texts, labels


def main() -> None:
    texts, labels = load_dataset()
    print(f"Loaded {len(texts)} training examples across {len(set(labels))} intents.")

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
    cv_scores = cross_val_score(build_pipeline(), texts, labels, cv=cv, scoring="f1_macro")
    cv_macro_f1 = float(np.mean(cv_scores))
    print(f"5-Fold CV Macro F1: {cv_macro_f1:.4f} (std={np.std(cv_scores):.4f})")

    saved_path = save_model(
        pipeline,
        metrics={
            "test_accuracy": round(test_acc, 4),
            "macro_f1": round(test_macro_f1, 4),
            "cv_macro_f1": round(cv_macro_f1, 4),
        },
        model_path=DEFAULT_MODEL_PATH,
    )
    print(f"\nSaved trained model to {saved_path}")


if __name__ == "__main__":
    main()
