# Codveda ML Tasks (Preprocess, Linear Regression, KNN)

This repository contains small, self-contained machine learning scripts for common beginner workflows:

- **Task 1**: Dataset preprocessing (handle missing values, encode categoricals, scale numerics, split train/test)
- **Task 2**: Train and evaluate a **Linear Regression** model (housing-style dataset)
- **Task 3**: Train and evaluate a **K-Nearest Neighbors (KNN)** classifier (Iris dataset)

The scripts are written to be runnable from the command line and save outputs (processed data / models) to disk.

---

## Project structure

- `task1_preprocess.py`: preprocessing pipeline + train/test split + exports artifacts
- `task2_linear_regression.py`: linear regression training + evaluation + saves model
- `task3_knn_classifier.py`: KNN training + evaluation across multiple \(k\) values
- `data/`
  - `raw/`: expected location for raw input datasets (CSV)
  - `processed/`: generated outputs from preprocessing
- `models/`: saved trained models
- `outputs/`: optional folder for any generated results/figures (not required by scripts)
- `requirements.txt`: Python dependencies
- `myenv/`: local virtual environment (if present on your machine)
- `nb1.ipynb`: notebook used for experimentation (optional)

---

## Setup

### Prerequisites

- **Python 3.10+** recommended

### Install dependencies

Create/activate a virtual environment (optional but recommended), then install requirements:

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
```

---

## Data expectations

### Task 1 / Task 3 (Iris)

Default input path: `data/raw/iris.csv`

- Must be a CSV with a target column named **`species`** by default
- You can override target name with `--target`

### Task 2 (Housing / Boston-style)

Default input path: `data/raw/housing.csv`

- Expected format: **space-separated**, **no header**
- The script assigns the classic Boston Housing column set and expects the last column to be **`MEDV`** (target)

---

## Run the scripts

### Task 1: Preprocess dataset

Runs preprocessing and writes processed train/test splits + a saved preprocessor:

```bash
python task1_preprocess.py
```

Common options:

```bash
python task1_preprocess.py --input data/raw/iris.csv --target species --out-dir data/processed
```

Outputs (default `data/processed/`):

- `X_train.csv`, `X_test.csv`
- `y_train.csv`, `y_test.csv`
- `preprocessor.joblib`

### Task 2: Linear regression (housing)

Train/evaluate a linear regression model and save it:

```bash
python task2_linear_regression.py
```

Common options:

```bash
python task2_linear_regression.py --input data/raw/housing.csv --out-dir models
```

Output (default `models/`):

- `linear_regression_housing.joblib`

### Task 3: KNN classifier (Iris)

Evaluate KNN across multiple \(k\) values:

```bash
python task3_knn_classifier.py
```

Common options:

```bash
python task3_knn_classifier.py --input data/raw/iris.csv --target species --k-values 3 5 7 9
```

---

## Notes

- **No `.env` required**: the scripts don’t rely on environment variables or external services.
- If you add your own datasets, place them under `data/raw/` and pass the path via `--input`.

