
"""Evaluate the selected model on the untouched test set and log final outputs."""

from pathlib import Path
import json
import os

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

TARGET = "is_major_disaster"
TRACKING_DB = PROJECT_DIR / "mlflow.db"


def calculate_metrics(actual, predicted):
    """Calculate classification evaluation metrics."""

    return {
        "accuracy": float(
            accuracy_score(actual, predicted)
        ),
        "precision": float(
            precision_score(actual, predicted, zero_division=0)
        ),
        "recall": float(
            recall_score(actual, predicted, zero_division=0)
        ),
        "f1_score": float(
            f1_score(actual, predicted, zero_division=0)
        ),
    }


def main():

    # --------------------------------------------------
    # 1. Define required file paths
    # --------------------------------------------------

    x_path = DATA_DIR / "X_test.csv"
    y_path = DATA_DIR / "y_test.csv"

    model_path = MODELS_DIR / "best_disaster_model.pkl"
    info_path = RESULTS_DIR / "best_model_info.json"

    required_files = [
        x_path,
        y_path,
        model_path,
        info_path,
    ]

    for path in required_files:
        if not path.exists():
            raise FileNotFoundError(
                f"Required file missing: {path}. "
                "Run previous pipeline stages first."
            )

    # --------------------------------------------------
    # 2. Load test data and selected model
    # --------------------------------------------------

    X_test = pd.read_csv(x_path)

    y_test = pd.read_csv(y_path)[TARGET].astype(int)

    model = joblib.load(model_path)

    info = json.loads(
        info_path.read_text(encoding="utf-8")
    )

    # --------------------------------------------------
    # 3. Generate predictions
    # --------------------------------------------------

    predictions = model.predict(X_test)

    final_metrics = calculate_metrics(
        y_test,
        predictions,
    )

    # --------------------------------------------------
    # 4. Save final evaluation results
    # --------------------------------------------------

    RESULTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Final evaluation metrics
    pd.DataFrame([
        {
            "model": info["best_model"],
            **final_metrics,
        }
    ]).to_csv(
        RESULTS_DIR / "final_test_evaluation.csv",
        index=False,
    )

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True,
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULTS_DIR / "final_classification_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        predictions,
    )

    pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"],
    ).to_csv(
        RESULTS_DIR / "final_confusion_matrix.csv"
    )

    # Actual vs predicted values
    pd.DataFrame({
        "actual": y_test.reset_index(drop=True),
        "predicted": pd.Series(predictions),
    }).to_csv(
        RESULTS_DIR / "final_test_predictions.csv",
        index=False,
    )

    # --------------------------------------------------
    # 5. Configure MLflow
    # --------------------------------------------------

    tracking_uri = os.getenv(
        "MLFLOW_TRACKING_URI",
        f"sqlite:///{TRACKING_DB}",
    )

    mlflow.set_tracking_uri(tracking_uri)

    mlflow.set_experiment(
        "Disaster_Model_Comparison"
    )

    # --------------------------------------------------
    # 6. Log final evaluation to MLflow
    # --------------------------------------------------

    with mlflow.start_run(
        run_name="Best_Disaster_Model_Final"
    ):

        mlflow.log_param(
            "selected_algorithm",
            info["best_model"],
        )

        mlflow.log_param(
            "selection_metric",
            "mean_cv_f1",
        )

        mlflow.log_metric(
            "best_cv_f1",
            float(info["best_cv_f1"]),
        )

        # Log final test metrics
        for key, value in final_metrics.items():

            mlflow.log_metric(
                f"final_test_{key}",
                value,
            )

        # Log evaluation artifacts
        artifact_files = [
            "best_model_info.json",
            "final_test_evaluation.csv",
            "final_classification_report.csv",
            "final_confusion_matrix.csv",
            "final_test_predictions.csv",
            "optuna_model_comparison.csv",
        ]

        for filename in artifact_files:

            path = RESULTS_DIR / filename

            if path.exists():
                mlflow.log_artifact(str(path))

        # Log requirements file
        requirements_path = PROJECT_DIR / "requirements.txt"

        if requirements_path.exists():

            mlflow.log_artifact(
                str(requirements_path),
                artifact_path="project_files",
            )

        # Log selected model
        mlflow.sklearn.log_model(
            model,
            name="best_disaster_prediction_pipeline",
            skops_trusted_types=[
                "numpy.dtype",
                "sklearn.tree._tree.Tree",
            ],
        )

    # --------------------------------------------------
    # 7. Print final evaluation results
    # --------------------------------------------------

    print("\nSelected model:", info["best_model"])

    print("\nFinal test metrics:")

    for key, value in final_metrics.items():

        print(f"{key}: {value:.4f}")

    print("\nEvaluation files saved in:", RESULTS_DIR)

    print("\nModel evaluation completed successfully.")


if __name__ == "__main__":
    main()
