"""
Evaluation script for the trained intent classifier.
Prints the full classification report, confusion matrix, and misclassified
examples on the held-out 20% test split.
"""

from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from triage.classifier import load_model
from train import load_dataset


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
    for actual, pred, text in misclassified:
        print(f"  [{actual} -> {pred}] {text}")


if __name__ == "__main__":
    main()
