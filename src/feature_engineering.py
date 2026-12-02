
"""
Create deterministic features and save X/y train/test files.

Learned transformations (imputation, scaling, one-hot encoding) remain
inside an sklearn Pipeline so each cross-validation fold learns them
independently.
"""

from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"

TRAIN_INPUT = DATA_DIR / "train.csv"
TEST_INPUT = DATA_DIR / "test.csv"

TARGET = "is_major_disaster"


def prepare_features(data):
    """Create deterministic features and remove leakage columns."""

    data = data.copy()

    # 1. Extract year and month from date.
    if "date" in data.columns:
        dates = pd.to_datetime(data["date"], errors="coerce")

        data["year"] = dates.dt.year
        data["month"] = dates.dt.month.astype("Int64").astype("string")

        data = data.drop(columns=["date"])

    # 2. Convert aid_provided into numeric values.
    if "aid_provided" in data.columns:
        aid = (
            data["aid_provided"]
            .astype("string")
            .str.strip()
            .str.lower()
        )

        data["aid_provided"] = aid.map({
            "yes": 1,
            "no": 0
        })

    # 3. Calculate economic loss per person.
    required_columns = {
        "estimated_economic_loss_usd",
        "affected_population"
    }

    if required_columns.issubset(data.columns):

        population = pd.to_numeric(
            data["affected_population"],
            errors="coerce"
        )

        loss = pd.to_numeric(
            data["estimated_economic_loss_usd"],
            errors="coerce"
        )

        # Zero or missing population cannot be used as a denominator.
        valid_population = population.where(population > 0)

        data["economic_loss_per_person"] = (
            loss / valid_population
        )

        # Replace infinite values with missing values.
        data["economic_loss_per_person"] = (
            data["economic_loss_per_person"]
            .replace([np.inf, -np.inf], np.nan)
        )

        # Flag records where affected population is zero.
        data["no_affected_population"] = (
            population.eq(0)
            .fillna(False)
            .astype(int)
        )

    # 4. Remove identifiers and leakage-related columns.
    drop_columns = [
        "event_id",
        "severity_level",
        "day",
        TARGET
    ]

    data = data.drop(
        columns=[
            col for col in drop_columns
            if col in data.columns
        ]
    )

    # 5. Ensure the feature DataFrame has unique column names.
    if not data.columns.is_unique:
        raise ValueError("Duplicate feature column names detected.")

    return data


def transform_split(input_path):
    """Load a split and separate features and target."""

    data = pd.read_csv(input_path)

    if data.empty:
        raise ValueError(f"The dataset is empty: {input_path}")

    if TARGET not in data.columns:
        raise ValueError(
            f"Target '{TARGET}' not found in {input_path}"
        )

    # Separate target before feature engineering.
    X = data.drop(columns=[TARGET])
    y = pd.to_numeric(data[TARGET], errors="coerce")

    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError(
            f"Target '{TARGET}' must contain only 0 and 1."
        )

    y = y.astype(int)

    X = prepare_features(X)

    if X.empty or X.shape[1] == 0:
        raise ValueError("No features available after feature engineering.")

    return X, y


def main():
    """Generate and save engineered train/test features."""

    # 1. Check input files.
    for path in (TRAIN_INPUT, TEST_INPUT):
        if not path.exists():
            raise FileNotFoundError(
                f"Run data_preprocessing.py first. Missing: {path}"
            )

    # 2. Transform training and testing data.
    X_train, y_train = transform_split(TRAIN_INPUT)
    X_test, y_test = transform_split(TEST_INPUT)

    # 3. Ensure feature columns match.
    if not X_train.columns.equals(X_test.columns):
        raise ValueError(
            "Training and testing feature columns do not match."
        )

    # 4. Prepare output datasets.
    outputs = {
        "X_train.csv": X_train,
        "X_test.csv": X_test,
        "y_train.csv": y_train.to_frame(TARGET),
        "y_test.csv": y_test.to_frame(TARGET)
    }

    # 5. Save engineered datasets.
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    for filename, frame in outputs.items():
        frame.to_csv(DATA_DIR / filename, index=False)

    print("\nFeature engineering completed successfully!")

    print("\nDataset shapes:")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("y_train:", y_train.shape)
    print("y_test:", y_test.shape)

    print("\nSaved files:")
    for filename in outputs:
        print(DATA_DIR / filename)


if __name__ == "__main__":
    main()
