from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import dump
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def load_housing_dataset(path: Path) -> pd.DataFrame:
    # Boston housing dataset: 13 features + 1 target (MEDV), space-separated, no header.
    columns = [
        "CRIM",
        "ZN",
        "INDUS",
        "CHAS",
        "NOX",
        "RM",
        "AGE",
        "DIS",
        "RAD",
        "TAX",
        "PTRATIO",
        "B",
        "LSTAT",
        "MEDV",  # target (median house value)
    ]
    df = pd.read_csv(path, sep=r"\s+", header=None, names=columns)
    return df


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Task 2: simple linear regression model for house prices."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/housing.csv"),
        help="Path to raw housing dataset (Boston housing format).",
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
        "--out-dir",
        type=Path,
        default=Path("models"),
        help="Directory to store trained model.",
    )
    args = parser.parse_args()

    df = load_housing_dataset(args.input)

    X = df.drop(columns=["MEDV"])
    y = df["MEDV"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    model = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("regressor", LinearRegression()),
        ]
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)

    print(f"R^2 on test set: {r2:.4f}")
    print(f"MSE on test set: {mse:.4f}")

    # Interpret coefficients in original feature order
    reg: LinearRegression = model.named_steps["regressor"]
    coefs = reg.coef_
    intercept = reg.intercept_

    print("\nIntercept:", f"{intercept:.4f}")
    print("Coefficients (per standardized feature):")
    for name, coef in zip(X.columns, coefs):
        print(f"  {name:8s}: {coef: .4f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = args.out_dir / "linear_regression_housing.joblib"
    dump(model, model_path)
    print(f"\nSaved trained model to: {model_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

