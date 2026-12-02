
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

# Add the project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src import monitor_drift as md

@pytest.fixture
def disaster_data():
    """Create representative DisasterWatch feature data for testing."""
    rng = np.random.default_rng(42)
    n = 100

    data = {
        "disaster_type": rng.choice(
            ["Flood", "Earthquake", "Cyclone"], n
        ),
        "location": rng.choice(
            ["Delhi", "Mumbai", "Chennai"], n
        ),
        "latitude": rng.uniform(8, 35, n),
        "longitude": rng.uniform(68, 97, n),
        "affected_population": rng.integers(100, 10000, n),
        "estimated_economic_loss_usd": rng.uniform(10000, 1000000, n),
        "response_time_hours": rng.uniform(1, 48, n),
        "aid_provided": rng.uniform(1000, 50000, n),
        "infrastructure_damage_index": rng.uniform(0, 1, n),
        "year": rng.integers(2020, 2026, n),
        "month": rng.integers(1, 13, n),
        "economic_loss_per_person": rng.uniform(1, 500, n),
        "no_affected_population": rng.integers(0, 2, n),
    }

    return pd.DataFrame(data)[md.FEATURE_COLUMNS]


def test_log_inference_writes_record(disaster_data, tmp_path):
    """Check whether one disaster prediction is saved correctly."""
    log_path = tmp_path / "inference_logs.csv"

    input_df = disaster_data.iloc[[0]].copy()

    md.log_inference(
        input_df=input_df,
        prediction=1,
        major_probability=0.87,
        log_path=log_path,
    )

    assert log_path.exists()

    logged_data = pd.read_csv(log_path)

    assert len(logged_data) == 1
    assert logged_data.loc[0, "predicted_class"] == 1
    assert logged_data.loc[0, "major_probability"] == pytest.approx(0.87)

    for column in md.FEATURE_COLUMNS:
        assert column in logged_data.columns


def test_analyze_drift_no_drift_when_identical(disaster_data):
    """Identical reference and current data should not show drift."""
    report = md.analyze_drift(
        reference_df=disaster_data,
        current_df=disaster_data.copy(),
    )

    assert report["dataset_drift_detected"] is False
    assert report["drifted_features"] == 0
    assert report["total_features"] == len(md.FEATURE_COLUMNS)


def test_analyze_drift_detects_distribution_shift(disaster_data):
    """Large changes in disaster features should trigger drift."""
    current_data = disaster_data.copy()

    for column in md.NUMERIC_FEATURES:
        current_data[column] = (
            pd.to_numeric(current_data[column]) + 100000
        )

    for column in md.CATEGORICAL_FEATURES:
        current_data[column] = "New_Category"

    report = md.analyze_drift(
        reference_df=disaster_data,
        current_df=current_data,
    )

    assert report["dataset_drift_detected"] is True
    assert report["drifted_features"] > 0
    assert report["drift_share_pct"] > 0


def test_generate_alert_markdown_creates_valid_report(
    disaster_data, tmp_path
):
    """Check whether the Markdown drift alert is generated."""
    current_data = disaster_data.copy()

    for column in md.NUMERIC_FEATURES:
        current_data[column] = (
            pd.to_numeric(current_data[column]) + 100000
        )

    for column in md.CATEGORICAL_FEATURES:
        current_data[column] = "New_Category"

    report = md.analyze_drift(
        reference_df=disaster_data,
        current_df=current_data,
    )

    output_path = tmp_path / "drift_alert.md"

    result = md.generate_alert_markdown(
        report=report,
        output_path=output_path,
    )

    assert output_path.exists()
    assert output_path.stat().st_size > 0
    assert isinstance(result, str)
    assert len(result) > 0


def test_send_drift_alert_graceful_without_webhook(
    disaster_data, monkeypatch
):
    """Missing webhook configuration should not crash monitoring."""
    monkeypatch.delenv("ALERT_WEBHOOK_URL", raising=False)
    monkeypatch.delenv("SLACK_WEBHOOK_URL", raising=False)

    report = md.analyze_drift(
        reference_df=disaster_data,
        current_df=disaster_data.copy(),
    )

    result = md.send_drift_alert(
        report=report,
        webhook_url=None,
    )

    assert result is False
