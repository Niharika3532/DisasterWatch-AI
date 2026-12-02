
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import pytest

MODEL_PATH = Path("models/best_disaster_model.pkl")

FEATURES = [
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

VALID_CLASSES = {0, 1}


@pytest.fixture(scope="module")
def model():
    assert MODEL_PATH.exists(), f"Champion model not found at {MODEL_PATH}"
    return joblib.load(MODEL_PATH)


def test_model_pipeline_structure(model):
    """Ensure the champion is a Pipeline with preprocessing and Model stages."""
    assert hasattr(model, "steps"), "Model should be a scikit-learn Pipeline"
    step_names = [name for name, _ in model.steps]
    assert len(step_names) >= 2, "Pipeline should contain preprocessing and Model stages"


def test_single_row_inference(model):
    """Test inference on a typical disaster event."""
    test_data = pd.read_csv("data/processed/X_test.csv")
    sample = test_data[FEATURES].iloc[[0]]

    pred = model.predict(sample)
    assert len(pred) == 1
    assert pred[0] in VALID_CLASSES


def test_batch_inference_and_probabilities(model):
    """Test batch inference and verify probability distributions sum to ~1.0."""
    test_data = pd.read_csv("data/processed/X_test.csv")
    batch = test_data[FEATURES].head(3)

    preds = model.predict(batch)
    assert len(preds) == 3
    for p in preds:
        assert p in VALID_CLASSES

    if hasattr(model, "predict_proba"):
        probas = model.predict_proba(batch)
        assert probas.shape == (3, len(model.classes_))
        for row in probas:
            assert np.isclose(np.sum(row), 1.0, atol=1e-5)


def test_prediction_determinism(model):
    """Ensure identical inputs yield identical outputs (deterministic)."""
    test_data = pd.read_csv("data/processed/X_test.csv")
    sample = test_data[FEATURES].iloc[[0]]

    pred_1 = model.predict(sample)[0]
    pred_2 = model.predict(sample)[0]
    assert pred_1 == pred_2
