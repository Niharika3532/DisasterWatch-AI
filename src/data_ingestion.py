
"""Load and validate the synthetic disaster dataset."""

from pathlib import Path
import pandas as pd

# Project directory
PROJECT_DIR = Path(__file__).resolve().parents[1]

# Input and output paths
RAW_PATH = PROJECT_DIR / "data" / "raw" / "synthetic_disaster_events_2025.csv"
OUTPUT_PATH = PROJECT_DIR / "data" / "ingested" / "disaster.csv"

TARGET = "is_major_disaster"


def load_data(path=RAW_PATH):
    """Load the raw dataset and validate it."""

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {path}\n"
            "Place synthetic_disaster_events_2025.csv inside the data/raw folder."
        )

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError("The dataset is empty.")

    if TARGET not in data.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    if data[TARGET].isna().any():
        raise ValueError(f"Target column '{TARGET}' contains missing values.")

    if data[TARGET].nunique() != 2:
        raise ValueError(
            "This project expects a binary target with exactly 2 classes."
        )

    return data


def main():
    """Load, validate, and save the ingested dataset."""

    data = load_data()

    # Create output directory if it does not exist
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Save ingested dataset
    data.to_csv(OUTPUT_PATH, index=False)

    print("Data ingestion completed successfully!")
    print("Dataset shape:", data.shape)
    print("\nTarget distribution:")
    print(data[TARGET].value_counts())
    print("\nSaved to:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
