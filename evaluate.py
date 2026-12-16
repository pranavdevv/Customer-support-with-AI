"""
Evaluation script for the trained intent classifier.
Prints the full classification report, confusion matrix, and misclassified
examples on the held-out 20% Bitext test split, then accuracy on
data/realistic_eval.csv: hand-written tickets in a realistic style (longer, more
conversational than Bitext), to check how well the model generalises beyond the
dataset's own phrasing.
"""

import csv
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split

from triage.classifier import load_model
from triage.preprocess import clean
from train import load_dataset

REALISTIC_EVAL_PATH = Path(__file__).resolve().parent / "data" / "realistic_eval.csv"


def main() -> None:
    texts, labels = load_dataset()
    _, X_test, _, y_test = train_test_split(
        texts,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=42,
    )

    bundle = load_model()
    pipeline = bundle["pipeline"]
    classes = list(pipeline.classes_)
    y_pred = pipeline.predict(X_test)

    print("Classification Report (20% held-out split):")
    print(classification_report(y_test, y_pred, digits=4))

    cm = confusion_matrix(y_test, y_pred, labels=classes)
    header = "actual \\ pred".ljust(14) + " ".join(c[:8].rjust(9) for c in classes)
    print("Confusion Matrix:")
    print(header)
    for label, row in zip(classes, cm):
        row_str = " ".join(str(val).rjust(9) for val in row)
        print(label[:12].ljust(14) + row_str)

    misclassified = [
        (actual, pred, text)
        for text, actual, pred in zip(X_test, y_test, y_pred)
        if actual != pred
    ]
    print(f"\nMisclassified examples ({len(misclassified)}/{len(y_test)}):")
    for actual, pred, text in misclassified[:30]:
        print(f"  [{actual} -> {pred}] {text}")
    if len(misclassified) > 30:
        print(f"  ... and {len(misclassified) - 30} more")

    with REALISTIC_EVAL_PATH.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    real_texts = [r["text"] for r in rows]
    real_labels = [r["category"] for r in rows]
    real_pred = pipeline.predict([clean(t) for t in real_texts])
    print(f"\nRealistic tickets ({len(rows)} hand-written, data/realistic_eval.csv):")
    print(f"  Accuracy: {accuracy_score(real_labels, real_pred):.4f}")
    print(f"  Macro F1: {f1_score(real_labels, real_pred, average='macro'):.4f}")
    for text, actual, pred in zip(real_texts, real_labels, real_pred):
        if actual != pred:
            print(f"  [{actual} -> {pred}] {text}")


if __name__ == "__main__":
    main()
