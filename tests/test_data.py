
from pathlib import Path
import pandas as pd
import pytest

# =========================================================
# FILE PATHS
# =========================================================

RAW_DATA_PATH = Path("data/raw/synthetic_disaster_events_2025.csv")

TRAIN_FEATURES_PATH = Path("data/processed/X_train.csv")
TEST_FEATURES_PATH = Path("data/processed/X_test.csv")

TRAIN_TARGET_PATH = Path("data/processed/y_train.csv")
TEST_TARGET_PATH = Path("data/processed/y_test.csv")


# =========================================================
# EXPECTED DATASET SCHEMA
# =========================================================


EXPECTED_RAW_FEATURES = [
    "event_id",
    "disaster_type",
    "location",
    "latitude",
    "longitude",
    "date",
    "severity_level",
    "affected_population",
    "estimated_economic_loss_usd",
    "response_time_hours",
    "aid_provided",
    "infrastructure_damage_index",
]

EXPECTED_FEATURES = [
    "disaster_type",
    "location",
    "latitude",
    "longitude",
    "affected_population",
    "estimated_economic_loss_usd",
    "response_time_hours",
    "aid_provided",
    "infrastructure_damage_index",
    "year",
    "month",
    "economic_loss_per_person",
    "no_affected_population",
]

EXPECTED_TARGET = "is_major_disaster"

VALID_CLASSES = {0, 1}

EXPECTED_RAW_ROWS = 20000
EXPECTED_TRAIN_ROWS = 16000
EXPECTED_TEST_ROWS = 4000


# =========================================================
# TEST 1: RAW DATASET VALIDATION
# =========================================================

def test_raw_dataset_exists_and_valid():
    """Verify raw disaster dataset exists and has expected columns."""

    assert RAW_DATA_PATH.exists(), (
        f"Raw dataset not found at {RAW_DATA_PATH}"
    )

    df = pd.read_csv(RAW_DATA_PATH)

    assert len(df) == EXPECTED_RAW_ROWS, (
        f"Expected {EXPECTED_RAW_ROWS} rows in raw dataset, "
        f"got {len(df)}"
    )

    for col in EXPECTED_RAW_FEATURES + [EXPECTED_TARGET]:
        assert col in df.columns, (
            f"Missing column {col} in raw dataset"
        )

    assert set(df[EXPECTED_TARGET].dropna().unique()) == VALID_CLASSES, (
        "Unexpected target classes found in raw dataset"
    )


# =========================================================
# TEST 2: PREPROCESSED TRAIN AND TEST SPLIT VALIDATION
# =========================================================

def test_preprocessed_splits_exist_and_consistent():
    """Verify train and test files exist and have consistent rows and columns."""

    required_files = [
        TRAIN_FEATURES_PATH,
        TEST_FEATURES_PATH,
        TRAIN_TARGET_PATH,
        TEST_TARGET_PATH,
    ]

    for file_path in required_files:
        assert file_path.exists(), (
            f"Processed dataset not found at {file_path}"
        )

    X_train = pd.read_csv(TRAIN_FEATURES_PATH)
    X_test = pd.read_csv(TEST_FEATURES_PATH)

    y_train = pd.read_csv(TRAIN_TARGET_PATH)
    y_test = pd.read_csv(TEST_TARGET_PATH)

    # Verify expected train/test row counts
    assert len(X_train) == EXPECTED_TRAIN_ROWS
    assert len(X_test) == EXPECTED_TEST_ROWS

    # Verify total split rows
    total_rows = len(X_train) + len(X_test)

    assert total_rows == EXPECTED_RAW_ROWS, (
        f"Expected {EXPECTED_RAW_ROWS} rows across splits, "
        f"got {total_rows}"
    )

    # Verify expected feature columns
    assert X_train.columns.tolist() == EXPECTED_FEATURES
    assert X_test.columns.tolist() == EXPECTED_FEATURES

    # Verify target columns
    assert EXPECTED_TARGET in y_train.columns
    assert EXPECTED_TARGET in y_test.columns

    # Verify feature and target row counts match
    assert len(X_train) == len(y_train)
    assert len(X_test) == len(y_test)

    # Verify both splits contain both target classes
    assert set(y_train[EXPECTED_TARGET].unique()) == VALID_CLASSES
    assert set(y_test[EXPECTED_TARGET].unique()) == VALID_CLASSES
