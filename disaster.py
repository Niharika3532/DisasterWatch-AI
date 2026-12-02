"""
Disaster Prediction - End-to-End ML + Optuna + MLflow
----------------------------------------------------
Run from the project directory:
    python disaster.py

Expected project file:
    synthetic_disaster_events_2025.csv

MLflow parallel-coordinates axes produced by this script:
    model_id, Scaler_id, train_time, test_time, model_size,
    train_accuracy, test_accuracy
"""

import os
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

import io
import json
import time
import warnings
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd

from optuna.integration.mlflow import MLflowCallback

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    OneHotEncoder,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.feature_selection import RFE
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

# ---------------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# ---------------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parent
DATA_PATH = PROJECT_DIR / "synthetic_disaster_events_2025.csv"
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = PROJECT_DIR / "models"

RESULTS_DIR.mkdir(exist_ok=True)
MODELS_DIR.mkdir(exist_ok=True)

TARGET = "is_major_disaster"
RANDOM_STATE = 42
TEST_SIZE = 0.20
N_TRIALS = 20
N_SPLITS = 5
SCORING = "f1"
N_JOBS = max(1, min(4, os.cpu_count() or 1))  # parallel CV / forest workers

# One shared experiment so all 5 algorithms can be compared together
# in the MLflow "Parallel Coordinates" plot.
EXPERIMENT_NAME = "Disaster_Model_Comparison"

# model_id axis: 1 to 5, one value per algorithm.
MODEL_ID_MAPPING = {
    "LogisticRegression": 1,
    "DecisionTree": 2,
    "RandomForest": 3,
    "SVC": 4,
    "GaussianNB": 5,
}

# Scaler_id axis: Optuna chooses the numeric scaler for every algorithm, and
# Scaler_id is calculated from the scaled training data (a value between 0 and 1).
SCALER_OPTIONS = ["standard", "minmax", "robust", "maxabs"]

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}\n"
        "Keep synthetic_disaster_events_2025.csv in the same folder as disaster.py."
    )

df = pd.read_csv(DATA_PATH)

print("\n========== SPRINT 1: DATA UNDERSTANDING ==========")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())
print("\nMissing values:")
print(df.isnull().sum())
print("\nDuplicate rows:", df.duplicated().sum())

df = df.drop_duplicates().copy()

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' is missing from the dataset.")

print("\nTarget distribution:")
print(df[TARGET].value_counts())
print("\nTarget percentages:")
print((df[TARGET].value_counts(normalize=True) * 100).round(2))

# ---------------------------------------------------------
# 3. FEATURE ENGINEERING
# ---------------------------------------------------------

def prepare_features(data: pd.DataFrame) -> pd.DataFrame:
    """Deterministic feature engineering (no statistics learned here)."""
    data = data.copy()

    if "date" in data.columns:
        dates = pd.to_datetime(data["date"], errors="coerce")
        data["year"] = dates.dt.year
        data["month"] = dates.dt.month.astype("Int64").astype(str)
        data = data.drop(columns=["date"])

    if "aid_provided" in data.columns:
        aid = data["aid_provided"].astype(str).str.strip().str.lower()
        data["aid_provided"] = aid.map({"yes": 1, "no": 0})

    if {
        "estimated_economic_loss_usd",
        "affected_population",
    }.issubset(data.columns):
        population = pd.to_numeric(
            data["affected_population"], errors="coerce"
        ).replace(0, np.nan)

        loss = pd.to_numeric(
            data["estimated_economic_loss_usd"], errors="coerce"
        )

        data["economic_loss_per_person"] = (loss / population).fillna(0)

        data["no_affected_population"] = (
            pd.to_numeric(data["affected_population"], errors="coerce")
            .fillna(0)
            .eq(0)
            .astype(int)
        )

    columns_to_drop = [
        col for col in ["event_id", "severity_level", TARGET, "day"]
        if col in data.columns
    ]
    data = data.drop(columns=columns_to_drop)

    return data


X = prepare_features(df.drop(columns=[TARGET]))
y = df[TARGET].astype(int)

if y.nunique() != 2:
    raise ValueError(
        f"This script expects a binary target, but found {y.nunique()} classes."
    )

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y,
)

print("\nTraining shape:", X_train.shape)
print("Testing shape:", X_test.shape)
print("Target leakage check: event_id and severity_level are excluded.")

# ---------------------------------------------------------
# 4. PREPROCESSING PIPELINE
# ---------------------------------------------------------

numeric_features = [
    "latitude",
    "longitude",
    "affected_population",
    "estimated_economic_loss_usd",
    "response_time_hours",
    "infrastructure_damage_index",
    "year",
    "economic_loss_per_person",
    "no_affected_population",
    "aid_provided",
]

categorical_features = [
    "disaster_type",
    "location",
    "month",
]

numeric_features = [c for c in numeric_features if c in X_train.columns]
categorical_features = [c for c in categorical_features if c in X_train.columns]

if not numeric_features and not categorical_features:
    raise ValueError("No usable feature columns were found.")


def make_scaler(scaler_name):
    """Return the numeric scaler for a scaler name."""
    scalers = {
        "none": "passthrough",
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "maxabs": MaxAbsScaler(),
    }
    return scalers[scaler_name]


def make_preprocessor(scaler_name="standard"):
    """Fresh preprocessor with the chosen numeric scaler."""
    return ColumnTransformer(
        transformers=[
            ("num", make_scaler(scaler_name), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def make_pipeline(model, scaler_name="standard"):
    """Fresh preprocessing + estimator pipeline."""
    return Pipeline(
        steps=[
            ("preprocessor", make_preprocessor(scaler_name)),
            ("model", model),
        ]
    )


def calculate_scaler_id(fitted_pipeline, data):
    """
    Scaler_id is calculated from the fitted scaling step.
    The numeric training data is passed through the fitted scaler, the average
    absolute scaled value is taken, and v / (1 + v) maps it into (0, 1).
    The id changes with the scaler that was used and the training data.
    """
    preprocessor = fitted_pipeline.named_steps["preprocessor"]
    transformed = np.asarray(preprocessor.transform(data), dtype=float)

    # ColumnTransformer puts the numeric block first.
    scaled_numeric = transformed[:, : len(numeric_features)]

    mean_abs_value = float(np.mean(np.abs(scaled_numeric)))
    return mean_abs_value / (1.0 + mean_abs_value)


# ---------------------------------------------------------
# 5. SPRINT 2: BASELINE MODEL COMPARISON
# ---------------------------------------------------------

print("\n========== SPRINT 2: BASELINE MODEL COMPARISON ==========")

baseline_models = {
    "LogisticRegression": LogisticRegression(
        max_iter=2000, random_state=RANDOM_STATE
    ),
    "DecisionTree": DecisionTreeClassifier(random_state=RANDOM_STATE),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=N_JOBS
    ),
    "SVC": SVC(),
    "GaussianNB": GaussianNB(),
}

baseline_rows = []

for model_name, estimator in baseline_models.items():
    model_pipeline = make_pipeline(estimator)
    model_pipeline.fit(X_train, y_train)
    predictions = model_pipeline.predict(X_test)

    row = {
        "model": model_name,
        "accuracy": accuracy_score(y_test, predictions),
        "precision": precision_score(y_test, predictions, zero_division=0),
        "recall": recall_score(y_test, predictions, zero_division=0),
        "f1_score": f1_score(y_test, predictions, zero_division=0),
    }
    baseline_rows.append(row)

    print(
        f"{model_name}: "
        f"Accuracy={row['accuracy']:.4f}, "
        f"Precision={row['precision']:.4f}, "
        f"Recall={row['recall']:.4f}, "
        f"F1={row['f1_score']:.4f}"
    )

baseline_df = pd.DataFrame(baseline_rows).sort_values(
    "f1_score", ascending=False
)
baseline_df.to_csv(
    RESULTS_DIR / "sprint2_baseline_comparison.csv",
    index=False,
)

# ---------------------------------------------------------
# 6. SPRINT 3: FEATURE IMPORTANCE AND FEATURE SELECTION
# ---------------------------------------------------------

print("\n========== SPRINT 3: FEATURE ANALYSIS ==========")

rf_for_importance = make_pipeline(
    RandomForestClassifier(
        n_estimators=200,
        random_state=RANDOM_STATE,
        n_jobs=N_JOBS,
    ),
)
rf_for_importance.fit(X_train, y_train)

fitted_preprocessor = rf_for_importance.named_steps["preprocessor"]
transformed_feature_names = fitted_preprocessor.get_feature_names_out()
importances = rf_for_importance.named_steps["model"].feature_importances_

importance_df = pd.DataFrame(
    {
        "feature": transformed_feature_names,
        "importance": importances,
    }
).sort_values("importance", ascending=False)

importance_df.to_csv(
    RESULTS_DIR / "sprint3_random_forest_feature_importance.csv",
    index=False,
)
importance_df.head(20).to_csv(
    RESULTS_DIR / "sprint3_top_20_features.csv",
    index=False,
)

X_train_transformed = fitted_preprocessor.transform(X_train)
rfe_estimator = LogisticRegression(
    max_iter=2000, random_state=RANDOM_STATE
)
n_select = min(20, X_train_transformed.shape[1])

rfe = RFE(
    estimator=rfe_estimator,
    n_features_to_select=n_select,
    step=5,
)
rfe.fit(X_train_transformed, y_train)

rfe_df = pd.DataFrame(
    {
        "feature": transformed_feature_names,
        "selected": rfe.support_,
        "ranking": rfe.ranking_,
    }
).sort_values(["selected", "ranking"], ascending=[False, True])

rfe_df.to_csv(
    RESULTS_DIR / "sprint3_rfe_selected_features.csv",
    index=False,
)

print("Saved Random Forest feature importance and RFE results.")

# ---------------------------------------------------------
# 7. METRIC AND MODEL-BUILDING HELPERS
# ---------------------------------------------------------

def calculate_metrics(actual, predicted):
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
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


def suggest_model_from_params(model_name, params):
    """Recreate an estimator from Optuna's best parameter dictionary."""
    p = dict(params)

    if model_name == "LogisticRegression":
        return LogisticRegression(
            C=p["C"],
            solver=p["solver"],
            class_weight=p["class_weight"],
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    if model_name == "DecisionTree":
        return DecisionTreeClassifier(
            criterion=p["criterion"],
            max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"],
            class_weight=p["class_weight"],
            random_state=RANDOM_STATE,
        )

    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=p["n_estimators"],
            criterion=p["criterion"],
            max_depth=p["max_depth"],
            min_samples_split=p["min_samples_split"],
            min_samples_leaf=p["min_samples_leaf"],
            max_features=p["max_features"],
            bootstrap=p["bootstrap"],
            class_weight=p["class_weight"],
            random_state=RANDOM_STATE,
            n_jobs=N_JOBS,
        )

    if model_name == "SVC":
        svc_params = {
            "C": p["C"],
            "kernel": p["kernel"],
            "class_weight": p["class_weight"],
        }
        if p["kernel"] in ["rbf", "poly", "sigmoid"]:
            svc_params["gamma"] = p["gamma"]
        if p["kernel"] == "poly":
            svc_params["degree"] = p["degree"]
        return SVC(cache_size=500, **svc_params)

    if model_name == "GaussianNB":
        return GaussianNB(var_smoothing=p["var_smoothing"])

    raise ValueError(f"Unknown model: {model_name}")


def suggest_model(trial, model_name):
    """Build a classifier using the current Optuna trial parameters."""

    if model_name == "LogisticRegression":
        return LogisticRegression(
            C=trial.suggest_float("C", 1e-3, 1e3, log=True),
            solver=trial.suggest_categorical(
                "solver", ["liblinear", "lbfgs"]
            ),
            class_weight=trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            max_iter=2000,
            random_state=RANDOM_STATE,
        )

    if model_name == "DecisionTree":
        return DecisionTreeClassifier(
            criterion=trial.suggest_categorical(
                "criterion", ["gini", "entropy", "log_loss"]
            ),
            max_depth=trial.suggest_int("max_depth", 2, 30),
            min_samples_split=trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            max_features=trial.suggest_categorical(
                "max_features", [None, "sqrt", "log2"]
            ),
            class_weight=trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            random_state=RANDOM_STATE,
        )

    if model_name == "RandomForest":
        return RandomForestClassifier(
            n_estimators=trial.suggest_int(
                "n_estimators", 100, 300, step=50
            ),
            criterion=trial.suggest_categorical(
                "criterion", ["gini", "entropy", "log_loss"]
            ),
            max_depth=trial.suggest_categorical(
                "max_depth", [None, 5, 10, 20, 30]
            ),
            min_samples_split=trial.suggest_int(
                "min_samples_split", 2, 20
            ),
            min_samples_leaf=trial.suggest_int(
                "min_samples_leaf", 1, 10
            ),
            max_features=trial.suggest_categorical(
                "max_features", ["sqrt", "log2", None]
            ),
            bootstrap=trial.suggest_categorical(
                "bootstrap", [True, False]
            ),
            class_weight=trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            random_state=RANDOM_STATE,
            n_jobs=1,
        )

    if model_name == "SVC":
        kernel = trial.suggest_categorical(
            "kernel", ["linear", "rbf"]
        )
        params = {
            "C": trial.suggest_float("C", 1e-3, 1e2, log=True),
            "kernel": kernel,
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
        }
        if kernel in ["rbf", "poly", "sigmoid"]:
            params["gamma"] = trial.suggest_float(
                "gamma", 1e-4, 1e-1, log=True
            )
        if kernel == "poly":
            params["degree"] = trial.suggest_int("degree", 2, 5)
        return SVC(cache_size=500, **params)

    if model_name == "GaussianNB":
        return GaussianNB(
            var_smoothing=trial.suggest_float(
                "var_smoothing", 1e-12, 1e-7, log=True
            )
        )

    raise ValueError(f"Unknown model: {model_name}")


# ---------------------------------------------------------
# 8. OPTUNA + MLFLOW HYPERPARAMETER TUNING
# ---------------------------------------------------------

print("\n========== OPTUNA + MLFLOW HYPERPARAMETER TUNING ==========")

MLFLOW_DB_PATH = PROJECT_DIR / "mlflow.db"
mlflow.set_tracking_uri(f"sqlite:///{MLFLOW_DB_PATH}")

print("MLflow Tracking URI:", mlflow.get_tracking_uri())

# Create requirements.txt if it does not already exist.
# If you already maintain this file, your existing contents are preserved.
REQUIREMENTS_PATH = PROJECT_DIR / "requirements.txt"
if not REQUIREMENTS_PATH.exists():
    REQUIREMENTS_PATH.write_text(
        "\\n".join([
            "mlflow",
            "optuna",
            "optuna-integration[mlflow]",
            "numpy",
            "pandas",
            "scikit-learn",
            "joblib",
            "streamlit",
        ]) + "\\n",
        encoding="utf-8",
    )
cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE,
)

tuning_results = {}
best_estimators = {}
comparison_rows = []

model_names = [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVC",
    "GaussianNB",
]

for model_name in model_names:
    print(f"\n--- Optimizing {model_name} ({N_TRIALS} trials) ---")

    model_id = MODEL_ID_MAPPING[model_name]

    # Create a separate experiment for each algorithm
    experiment_name = f"{model_name}_Experiment"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name=f"{model_name}_Optuna"):
        mlflow.log_param("algorithm", model_name)
        mlflow.log_param("n_trials", N_TRIALS)
        mlflow.log_param("cv_folds", N_SPLITS)
        mlflow.log_param("optimization_metric", SCORING)
        mlflow.log_param("random_state", RANDOM_STATE)

        def objective(trial):
            scaler_name = trial.suggest_categorical(
                "scaler", SCALER_OPTIONS
            )
            estimator = suggest_model(trial, model_name)
            trial_pipeline = make_pipeline(estimator, scaler_name)

            scores = cross_val_score(
                trial_pipeline,
                X_train,
                y_train,
                scoring=SCORING,
                cv=cv,
                n_jobs=N_JOBS,
                error_score="raise",
            )
            return float(scores.mean())

        mlflow_callback = MLflowCallback(
            tracking_uri=mlflow.get_tracking_uri(),
            metric_name="cv_f1",
            mlflow_kwargs={"nested": True},
            create_experiment=False,
        )

        study = optuna.create_study(
            direction="maximize",
            study_name=f"{model_name}_F1_Optimization",
            sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
        )

        tuning_start_time = time.time()

        study.optimize(
            objective,
            n_trials=N_TRIALS,
            callbacks=[mlflow_callback],
            show_progress_bar=False,
        )

        tuning_time = time.time() - tuning_start_time

        best_params = study.best_params
        best_cv_f1 = float(study.best_value)

        best_estimator = suggest_model_from_params(model_name, best_params)
        best_scaler = best_params["scaler"]
        best_pipeline = make_pipeline(best_estimator, best_scaler)

        # Fit best pipeline on the full training split.
        train_start_time = time.time()
        best_pipeline.fit(X_train, y_train)
        train_time = time.time() - train_start_time

        # Scaler_id calculated from the fitted scaling step (0 to 1).
        scaler_id = calculate_scaler_id(best_pipeline, X_train)

        train_predictions = best_pipeline.predict(X_train)
        train_metrics = calculate_metrics(y_train, train_predictions)

        test_start_time = time.time()
        test_predictions = best_pipeline.predict(X_test)
        test_time = time.time() - test_start_time
        test_metrics = calculate_metrics(y_test, test_predictions)

        # -------------------------------------------------
        # Prepare artifacts for THIS algorithm's MLflow run
        # -------------------------------------------------
        model_artifact_dir = (
            RESULTS_DIR / "mlflow_artifacts" / model_name
        )
        model_artifact_dir.mkdir(parents=True, exist_ok=True)

        # Save the fitted preprocessing + model pipeline.
        model_pipeline_path = model_artifact_dir / f"{model_name}_pipeline.pkl"
        joblib.dump(best_pipeline, model_pipeline_path)

        # Save the best parameters and evaluation metrics.
        with open(
            model_artifact_dir / "best_parameters.json",
            "w",
            encoding="utf-8",
        ) as artifact_file:
            json.dump(best_params, artifact_file, indent=4, default=str)

        model_metrics = {
            "algorithm": model_name,
            "best_cv_f1": best_cv_f1,
            "best_scaler": best_scaler,
            "train_metrics": train_metrics,
            "test_metrics": test_metrics,
            "train_time_seconds": train_time,
            "test_time_seconds": test_time,
            "tuning_time_seconds": tuning_time,
        }
        with open(
            model_artifact_dir / "model_metrics.json",
            "w",
            encoding="utf-8",
        ) as artifact_file:
            json.dump(model_metrics, artifact_file, indent=4, default=str)

        # Save classification report, confusion matrix, and row-level predictions.
        model_report = classification_report(
            y_test,
            test_predictions,
            zero_division=0,
            output_dict=True,
        )
        pd.DataFrame(model_report).transpose().to_csv(
            model_artifact_dir / "classification_report.csv"
        )

        model_cm = confusion_matrix(y_test, test_predictions)
        pd.DataFrame(
            model_cm,
            index=["Actual 0", "Actual 1"],
            columns=["Predicted 0", "Predicted 1"],
        ).to_csv(model_artifact_dir / "confusion_matrix.csv")

        pd.DataFrame({
            "actual": y_test.reset_index(drop=True),
            "predicted": pd.Series(test_predictions),
        }).to_csv(
            model_artifact_dir / "test_predictions.csv",
            index=False,
        )

        # Serialized size of the complete pipeline, in bytes.
        model_buffer = io.BytesIO()
        joblib.dump(best_pipeline, model_buffer)
        model_size = float(len(model_buffer.getvalue()))

        # ---- Metrics shown in the MLflow Parallel Coordinates plot ----
        mlflow.log_metric("model_id", float(model_id))
        mlflow.log_metric("Scaler_id", float(scaler_id))
        mlflow.log_param("best_scaler_name", best_scaler)
        mlflow.log_metric("train_time", train_time)
        mlflow.log_metric("test_time", test_time)
        mlflow.log_metric("model_size", model_size)
        mlflow.log_metric("train_accuracy", train_metrics["accuracy"])
        mlflow.log_metric("test_accuracy", test_metrics["accuracy"])

        # ---- Additional tracking ----
        mlflow.log_params(
            {f"best_{key}": str(value) for key, value in best_params.items()}
        )
        mlflow.log_metric("best_cv_f1", best_cv_f1)
        mlflow.log_metric("train_f1", train_metrics["f1_score"])
        mlflow.log_metric("test_precision", test_metrics["precision"])
        mlflow.log_metric("test_recall", test_metrics["recall"])
        mlflow.log_metric("test_f1", test_metrics["f1_score"])
        mlflow.log_metric("tuning_time_seconds", tuning_time)

        # Upload every output generated for this model to this model's run.
        mlflow.log_artifacts(
            str(model_artifact_dir),
            artifact_path=f"{model_name}_outputs",
        )

        # Upload the project dependency file to every model run.
        mlflow.log_artifact(
            str(REQUIREMENTS_PATH),
            artifact_path="project_files",
        )

        # Log the fitted sklearn pipeline as an MLflow model artifact.
        mlflow.sklearn.log_model(
            best_pipeline,
            name=f"{model_name.lower()}_pipeline",
            serialization_format="cloudpickle",
        )

        # Include shared analysis outputs in each algorithm run.
        shared_artifacts = [
            RESULTS_DIR / "sprint2_baseline_comparison.csv",
            RESULTS_DIR / "sprint3_random_forest_feature_importance.csv",
            RESULTS_DIR / "sprint3_top_20_features.csv",
            RESULTS_DIR / "sprint3_rfe_selected_features.csv",
        ]
        for artifact_path in shared_artifacts:
            if artifact_path.exists():
                mlflow.log_artifact(
                    str(artifact_path),
                    artifact_path="shared_analysis",
                )

        tuning_results[model_name] = {
            "best_params": best_params,
            "best_cv_f1": best_cv_f1,
            "tuning_time_seconds": tuning_time,
        }

        best_estimators[model_name] = best_pipeline

        comparison_rows.append(
            {
                "model": model_name,
                "model_id": model_id,
                "Scaler_id": scaler_id,
                "best_cv_f1": best_cv_f1,
                "train_accuracy": train_metrics["accuracy"],
                "test_accuracy": test_metrics["accuracy"],
                "test_precision": test_metrics["precision"],
                "test_recall": test_metrics["recall"],
                "test_f1": test_metrics["f1_score"],
                "train_time": train_time,
                "test_time": test_time,
                "model_size": model_size,
                "tuning_time_seconds": tuning_time,
            }
        )

        print(f"Model ID: {model_id} | Scaler: {best_scaler} | Scaler_id: {scaler_id:.4f}")
        print(f"Best CV F1: {best_cv_f1:.4f}")
        print("Best parameters:", best_params)
        print(
            f"Train accuracy: {train_metrics['accuracy']:.4f} | "
            f"Test accuracy: {test_metrics['accuracy']:.4f} | "
            f"Test F1: {test_metrics['f1_score']:.4f}"
        )


# ---------------------------------------------------------
# 9. SELECT THE BEST ALGORITHM AND SAVE RESULTS
# ---------------------------------------------------------

comparison_df = pd.DataFrame(comparison_rows).sort_values(
    "best_cv_f1",
    ascending=False,
)

comparison_path = RESULTS_DIR / "optuna_model_comparison.csv"
comparison_df.to_csv(comparison_path, index=False)

best_model_name = comparison_df.iloc[0]["model"]
best_pipeline = best_estimators[best_model_name]

print("\n========== FINAL MODEL SELECTION ==========")
print("Selected algorithm:", best_model_name)
print("Best cross-validation F1:", comparison_df.iloc[0]["best_cv_f1"])

final_predictions = best_pipeline.predict(X_test)
final_metrics = calculate_metrics(y_test, final_predictions)

pd.DataFrame([{"model": best_model_name, **final_metrics}]).to_csv(
    RESULTS_DIR / "final_test_evaluation.csv",
    index=False,
)

report = classification_report(
    y_test,
    final_predictions,
    zero_division=0,
    output_dict=True,
)
pd.DataFrame(report).transpose().to_csv(
    RESULTS_DIR / "final_classification_report.csv"
)

cm = confusion_matrix(y_test, final_predictions)
pd.DataFrame(
    cm,
    index=["Actual 0", "Actual 1"],
    columns=["Predicted 0", "Predicted 1"],
).to_csv(RESULTS_DIR / "final_confusion_matrix.csv")

best_model_path = MODELS_DIR / "best_disaster_model.pkl"
joblib.dump(best_pipeline, best_model_path)

best_model_info = {
    "best_model": best_model_name,
    "target": TARGET,
    "selection_metric": "mean cross-validation F1-score",
    "best_cv_f1": float(comparison_df.iloc[0]["best_cv_f1"]),
    "final_test_metrics": final_metrics,
    "best_params": tuning_results[best_model_name]["best_params"],
    "best_scaler": tuning_results[best_model_name]["best_params"].get("scaler"),
    "numeric_features": numeric_features,
    "categorical_features": categorical_features,
}

with open(
    RESULTS_DIR / "best_model_info.json",
    "w",
    encoding="utf-8",
) as file:
    json.dump(best_model_info, file, indent=4, default=str)

# ---------------------------------------------------------
# 10. LOG FINAL SELECTED MODEL TO MLFLOW
# ---------------------------------------------------------

final_experiment_name = f"{best_model_name}_Experiment"
mlflow.set_experiment(final_experiment_name)

with mlflow.start_run(run_name="Best_Disaster_Model_Final"):

    mlflow.log_param("selected_algorithm", best_model_name)
    mlflow.log_param("selection_metric", "mean_cv_f1")

    mlflow.log_metric(
        "best_cv_f1",
        float(comparison_df.iloc[0]["best_cv_f1"]),
    )

    for metric_name, metric_value in final_metrics.items():
        mlflow.log_metric(f"final_test_{metric_name}", metric_value)

    mlflow.log_artifact(str(comparison_path))
    mlflow.log_artifact(str(RESULTS_DIR / "final_test_evaluation.csv"))
    mlflow.log_artifact(str(RESULTS_DIR / "best_model_info.json"))
    mlflow.log_artifact(
        str(REQUIREMENTS_PATH),
        artifact_path="project_files",
    )

    # Also attach the selected model's complete output folder.
    selected_artifact_dir = (
        RESULTS_DIR / "mlflow_artifacts" / best_model_name
    )
    if selected_artifact_dir.exists():
        mlflow.log_artifacts(
            str(selected_artifact_dir),
            artifact_path="selected_model_outputs",
        )

    mlflow.sklearn.log_model(
        best_pipeline,
        name="best_disaster_prediction_pipeline",
        serialization_format="cloudpickle",
    )

# ---------------------------------------------------------
# 11. FINAL SUMMARY
# ---------------------------------------------------------

print("\nFinal test metrics:")
for metric_name, metric_value in final_metrics.items():
    print(f"{metric_name}: {metric_value:.4f}")

print("\nSaved best model:", best_model_path)
print("Saved comparison:", comparison_path)
print("Saved evaluation files in:", RESULTS_DIR)

print("\nRun MLflow UI from this project folder with:")
print(
    "mlflow ui --backend-store-uri sqlite:///mlflow.db "
    "--host 127.0.0.1 --port 5000"
)
print("\nNext: run app.py to use the saved model in Streamlit.")
