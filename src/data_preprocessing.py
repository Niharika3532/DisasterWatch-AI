
"""Clean the ingested data and create leakage-safe train/test splits."""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

PROJECT_DIR = Path(__file__).resolve().parents[1]

# Input and output paths
INPUT_PATH = PROJECT_DIR / "data" / "ingested" / "disaster.csv"

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
TRAIN_PATH = OUTPUT_DIR / "train.csv"
TEST_PATH = OUTPUT_DIR / "test.csv"

PARAMS_PATH = PROJECT_DIR / "params.yaml"

TARGET = "is_major_disaster"


def load_params():
    """Load preprocessing parameters from params.yaml."""

    if not PARAMS_PATH.exists():
        raise FileNotFoundError(f"Parameters file not found: {PARAMS_PATH}")

    with open(PARAMS_PATH, "r") as file:
        params = yaml.safe_load(file)

    test_size = params.get("test_size", 0.2)
    random_state = params.get("random_state", 42)

    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")

    return test_size, random_state


def preprocess_data(data):
    """Remove duplicates and validate the target column."""

    data = data.drop_duplicates().copy()

    if data.empty:
        raise ValueError("The dataset is empty after removing duplicates.")

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    data[TARGET] = pd.to_numeric(data[TARGET], errors="coerce")

    data = data.dropna(subset=[TARGET]).copy()

    if data.empty:
        raise ValueError("No valid target values remain after cleaning.")

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "The target must contain exactly two classes after cleaning."
        )

    if not data[TARGET].isin([0, 1]).all():
        raise ValueError("The target must contain only 0 and 1.")

    data[TARGET] = data[TARGET].astype(int)

    return data


def main():
    """Clean the data and create stratified train/test splits."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Run data_ingestion.py first. Missing dataset: {INPUT_PATH}"
        )

    test_size, random_state = load_params()

    data = pd.read_csv(INPUT_PATH)

    data = preprocess_data(data)

    # Separate features and target
    X = data.drop(columns=[TARGET])
    y = data[TARGET]

    # Create stratified train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y
    )

    # Combine features and target for saving
    train = X_train.copy()
    train[TARGET] = y_train

    test = X_test.copy()
    test[TARGET] = y_test

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Save train and test datasets
    train.to_csv(TRAIN_PATH, index=False)
    test.to_csv(TEST_PATH, index=False)

    print("Data preprocessing completed successfully!")
    print("Training data shape:", train.shape)
    print("Testing data shape:", test.shape)

    print("\nTraining target distribution:")
    print(train[TARGET].value_counts())

    print("\nTesting target distribution:")
    print(test[TARGET].value_counts())

    print("\nSaved files:")
    print(TRAIN_PATH)
    print(TEST_PATH)


if __name__ == "__main__":
    main()
