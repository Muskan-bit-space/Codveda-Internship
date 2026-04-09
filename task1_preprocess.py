from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = [c for c in X.columns if c not in numeric_features]

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Task 1: preprocess a raw dataset for ML (missing values, encoding, scaling, train/test split)."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/iris.csv"),
        help="Path to raw CSV dataset.",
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
        "--out-dir",
        type=Path,
        default=Path("data/processed"),
        help="Output directory for processed artifacts.",
    )
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    if args.target not in df.columns:
        raise SystemExit(f"Target column '{args.target}' not found. Available: {list(df.columns)}")

    X = df.drop(columns=[args.target])
    y = df[args.target]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=args.test_size,
        random_state=args.random_state,
        stratify=y if y.nunique() > 1 else None,
    )

    preprocessor = build_preprocessor(X_train)
    X_train_p = preprocessor.fit_transform(X_train)
    X_test_p = preprocessor.transform(X_test)

    feature_names = preprocessor.get_feature_names_out()
    X_train_df = pd.DataFrame(X_train_p, columns=feature_names)
    X_test_df = pd.DataFrame(X_test_p, columns=feature_names)

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train_df.to_csv(out_dir / "X_train.csv", index=False)
    X_test_df.to_csv(out_dir / "X_test.csv", index=False)
    y_train.to_frame(name=args.target).to_csv(out_dir / "y_train.csv", index=False)
    y_test.to_frame(name=args.target).to_csv(out_dir / "y_test.csv", index=False)
    dump(preprocessor, out_dir / "preprocessor.joblib")

    print(f"Wrote: {out_dir / 'X_train.csv'} ({X_train_df.shape})")
    print(f"Wrote: {out_dir / 'X_test.csv'} ({X_test_df.shape})")
    print(f"Wrote: {out_dir / 'y_train.csv'} ({y_train.shape})")
    print(f"Wrote: {out_dir / 'y_test.csv'} ({y_test.shape})")
    print(f"Wrote: {out_dir / 'preprocessor.joblib'}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
