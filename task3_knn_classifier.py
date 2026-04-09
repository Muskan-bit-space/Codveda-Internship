from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_iris(path: Path, target_col: str = "species") -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)
    if target_col not in df.columns:
        raise SystemExit(f"Target column '{target_col}' not found. Available: {list(df.columns)}")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Task 3: Train and evaluate a KNN classifier on the iris dataset."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/iris.csv"),
        help="Path to labeled classification dataset (default: iris).",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="species",
        help="Target column name.",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Test split fraction.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Random seed for split.",
    )
    parser.add_argument(
        "--k-values",
        type=int,
        nargs="+",
        default=[3, 5, 7, 9],
        help="List of K values to evaluate.",
    )
    args = parser.parse_args()

    X, y = load_iris(args.input, target_col=args.target)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y,
    )

    print(f"Train size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")
    print(f"Classes: {sorted(y.unique())}\n")

    for k_value in args.k_values:
        print("=" * 60)
        print(f"KNN with k = {k_value}")
        print("=" * 60)

        model = Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("knn", KNeighborsClassifier(n_neighbors=k_value)),
            ]
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        print(f"Accuracy: {acc:.4f}")

        cm = confusion_matrix(y_test, y_pred, labels=sorted(y.unique()))
        print("\nConfusion matrix (rows=true, cols=pred):")
        print(cm)

        print("\nClassification report (precision, recall, f1-score):")
        print(classification_report(y_test, y_pred))

    # Note: if you want a plotted confusion matrix, you can uncomment
    # the following lines in an interactive environment (Jupyter, etc.):
    # disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=sorted(y.unique()))
    # disp.plot()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

