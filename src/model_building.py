

"""Baseline comparison, Optuna tuning, multi-criteria selection,
and per-model MLflow artifact logging.
"""

from pathlib import Path
import io
import json
import os
import time
import warnings
from sklearn.impute import SimpleImputer
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import optuna
import pandas as pd
import yaml

from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    OneHotEncoder,
)
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold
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
)

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


# --------------------------------------------------
# 1. PROJECT PATHS AND DEFAULTS
# --------------------------------------------------

PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_DIR / "data" / "processed"
RESULTS_DIR = PROJECT_DIR / "results"
ARTIFACTS_DIR = RESULTS_DIR / "mlflow_artifacts"
MODELS_DIR = PROJECT_DIR / "models"

PARAMS_PATH = PROJECT_DIR / "params.yaml"
TRACKING_DB = PROJECT_DIR / "mlflow.db"
REQUIREMENTS_PATH = PROJECT_DIR / "requirements.txt"

TARGET = "is_major_disaster"
SCORING = "f1"

MODEL_NAMES = [
    "LogisticRegression",
    "DecisionTree",
    "RandomForest",
    "SVC",
    "GaussianNB",
]

SCALER_OPTIONS = [
    "standard",
    "minmax",
    "robust",
    "maxabs",
]

MODEL_ID_MAPPING = {
    name: i for i, name in enumerate(MODEL_NAMES, start=1)
}

N_JOBS = max(1, min(4, os.cpu_count() or 1))


# --------------------------------------------------
# 2. LOAD CONFIGURATION
# --------------------------------------------------

def load_config():
    if not PARAMS_PATH.exists():
        raise FileNotFoundError(
            f"params.yaml not found: {PARAMS_PATH}"
        )

    with open(PARAMS_PATH, "r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    random_state = int(config.get("random_state", 42))
    cv_folds = int(config.get("cv_folds", 5))
    n_trials = int(config.get("n_trials", 20))
    experiment_name = config.get(
        "experiment_name",
        "Disaster_Model_Comparison",
    )

    selection = config.get("selection", {})
    measurement = config.get("measurement", {})

    if cv_folds < 2:
        raise ValueError("cv_folds must be at least 2.")

    if n_trials < 1:
        raise ValueError("n_trials must be at least 1.")

    weights = selection.get("weights", {})
    weight_values = {
        "model_size_mb": float(weights.get("model_size_mb", 0.4)),
        "training_time_seconds": float(
            weights.get("training_time_seconds", 0.3)
        ),
        "prediction_time_ms": float(
            weights.get("prediction_time_ms", 0.3)
        ),
    }

    if any(value < 0 for value in weight_values.values()):
        raise ValueError("Selection weights cannot be negative.")

    if not np.isclose(sum(weight_values.values()), 1.0):
        raise ValueError("Selection weights must sum to 1.0.")

    config_result = {
        "random_state": random_state,
        "cv_folds": cv_folds,
        "n_trials": n_trials,
        "experiment_name": experiment_name,
        "selection": {
            "max_accuracy_gap_pct": float(
                selection.get("max_accuracy_gap_pct", 5.0)
            ),
            "accuracy_tolerance_pct": float(
                selection.get("accuracy_tolerance_pct", 1.0)
            ),
            "weights": weight_values,
            "fallback_if_none_eligible": selection.get(
                "fallback_if_none_eligible",
                "smallest_gap",
            ),
            "gap_penalty_in_search": bool(
                selection.get("gap_penalty_in_search", True)
            ),
            "gap_penalty_weight": float(
                selection.get("gap_penalty_weight", 1.0)
            ),
        },
        "measurement": {
            "training_time_repeats": int(
                measurement.get("training_time_repeats", 3)
            ),
            "prediction_n_samples": int(
                measurement.get("prediction_n_samples", 50)
            ),
            "prediction_repeats": int(
                measurement.get("prediction_repeats", 5)
            ),
        },
    }

    if config_result["selection"]["max_accuracy_gap_pct"] < 0:
        raise ValueError("Maximum accuracy gap cannot be negative.")

    if config_result["selection"]["accuracy_tolerance_pct"] < 0:
        raise ValueError("Accuracy tolerance cannot be negative.")

    if config_result["measurement"]["training_time_repeats"] < 1:
        raise ValueError("Training-time repeats must be at least 1.")

    if config_result["measurement"]["prediction_repeats"] < 1:
        raise ValueError("Prediction repeats must be at least 1.")

    if config_result["measurement"]["prediction_n_samples"] < 1:
        raise ValueError("Prediction sample count must be at least 1.")

    return config_result


# --------------------------------------------------
# 3. LOAD TRAINING DATA ONLY
# --------------------------------------------------

def load_training_data():
    x_path = DATA_DIR / "X_train.csv"
    y_path = DATA_DIR / "y_train.csv"

    required = [x_path, y_path]
    missing = [str(path) for path in required if not path.exists()]

    if missing:
        raise FileNotFoundError(
            "Run feature_engineering.py first. Missing: "
            + ", ".join(missing)
        )

    X = pd.read_csv(x_path)
    y_df = pd.read_csv(y_path)

    if TARGET not in y_df.columns:
        raise ValueError(f"Target column '{TARGET}' is missing.")

    y = y_df[TARGET].astype(int)

    if len(X) != len(y):
        raise ValueError("X_train and y_train have different row counts.")

    if X.empty:
        raise ValueError("Training features are empty.")

    if y.nunique() != 2:
        raise ValueError("The target must contain exactly two classes.")

    return X, y


# --------------------------------------------------
# 4. FEATURE COLUMNS AND PREPROCESSING
# --------------------------------------------------

def get_feature_columns(X):
    categorical = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric = [
        column for column in X.columns
        if column not in categorical
    ]

    return numeric, categorical



def make_preprocessor(scaler_name, numeric, categorical):
    scaler_map = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
        "maxabs": MaxAbsScaler(),
    }

    if scaler_name not in scaler_map:
        raise ValueError(f"Unknown scaler: {scaler_name}")

    transformers = []

    if numeric:
        numeric_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="median",
                    keep_empty_features=True,
                ),
            ),
            ("scaler", scaler_map[scaler_name]),
        ])

        transformers.append(
            ("num", numeric_pipeline, numeric)
        )

    if categorical:
        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(
                    strategy="most_frequent",
                    keep_empty_features=True,
                ),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ])

        transformers.append(
            ("cat", categorical_pipeline, categorical)
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )


def make_pipeline(estimator, scaler_name, numeric, categorical):
    return Pipeline([
        (
            "preprocessor",
            make_preprocessor(
                scaler_name,
                numeric,
                categorical,
            ),
        ),
        ("model", estimator),
    ])


# --------------------------------------------------
# 5. OPTUNA MODEL SEARCH SPACE
# --------------------------------------------------

def suggest_model(trial, name, random_state):
    if name == "LogisticRegression":
        return LogisticRegression(
            C=trial.suggest_float("C", 1e-3, 1e3, log=True),
            solver=trial.suggest_categorical(
                "solver", ["liblinear", "lbfgs"]
            ),
            class_weight=trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            max_iter=2000,
            random_state=random_state,
        )

    if name == "DecisionTree":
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
            random_state=random_state,
        )

    if name == "RandomForest":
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
            random_state=random_state,
            n_jobs=1,
        )

    if name == "SVC":
        kernel = trial.suggest_categorical(
            "kernel", ["linear", "rbf"]
        )

        params = {
            "C": trial.suggest_float(
                "C", 1e-3, 1e2, log=True
            ),
            "kernel": kernel,
            "class_weight": trial.suggest_categorical(
                "class_weight", [None, "balanced"]
            ),
            "cache_size": 500,
        }

        if kernel == "rbf":
            params["gamma"] = trial.suggest_float(
                "gamma", 1e-4, 1e-1, log=True
            )

        return SVC(**params)

    if name == "GaussianNB":
        return GaussianNB(
            var_smoothing=trial.suggest_float(
                "var_smoothing", 1e-12, 1e-7, log=True
            )
        )

    raise ValueError(f"Unknown model: {name}")


def build_best_model(name, params, random_state):
    p = dict(params)

    if name == "LogisticRegression":
        return LogisticRegression(
            C=p["C"],
            solver=p["solver"],
            class_weight=p["class_weight"],
            max_iter=2000,
            random_state=random_state,
        )

    if name == "DecisionTree":
        keys = [
            "criterion",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
            "class_weight",
        ]

        return DecisionTreeClassifier(
            **{key: p[key] for key in keys},
            random_state=random_state,
        )

    if name == "RandomForest":
        keys = [
            "n_estimators",
            "criterion",
            "max_depth",
            "min_samples_split",
            "min_samples_leaf",
            "max_features",
            "bootstrap",
            "class_weight",
        ]

        return RandomForestClassifier(
            **{key: p[key] for key in keys},
            random_state=random_state,
            n_jobs=N_JOBS,
        )

    if name == "SVC":
        keys = ["C", "kernel", "class_weight"]

        if p["kernel"] == "rbf":
            keys.append("gamma")

        return SVC(
            cache_size=500,
            **{key: p[key] for key in keys},
        )

    if name == "GaussianNB":
        return GaussianNB(
            var_smoothing=p["var_smoothing"]
        )

    raise ValueError(f"Unknown model: {name}")


# --------------------------------------------------
# 6. METRICS AND CROSS-VALIDATION
# --------------------------------------------------

def calculate_metrics(y_true, y_pred):
    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "precision": float(
            precision_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                y_true, y_pred, zero_division=0
            )
        ),
        "f1_score": float(
            f1_score(
                y_true, y_pred, zero_division=0
            )
        ),
    }


def evaluate_cv(pipeline, X, y, cv):
    """Calculate fold-level train and validation metrics."""

    train_accuracies = []
    validation_accuracies = []
    validation_f1_scores = []

    for train_index, validation_index in cv.split(X, y):
        X_fold_train = X.iloc[train_index]
        X_fold_validation = X.iloc[validation_index]

        y_fold_train = y.iloc[train_index]
        y_fold_validation = y.iloc[validation_index]

        fold_pipeline = clone(pipeline)

        fold_pipeline.fit(
            X_fold_train,
            y_fold_train,
        )

        train_predictions = fold_pipeline.predict(
            X_fold_train
        )

        validation_predictions = fold_pipeline.predict(
            X_fold_validation
        )

        train_accuracy = accuracy_score(
            y_fold_train,
            train_predictions,
        )

        validation_accuracy = accuracy_score(
            y_fold_validation,
            validation_predictions,
        )

        validation_f1 = f1_score(
            y_fold_validation,
            validation_predictions,
            zero_division=0,
        )

        train_accuracies.append(train_accuracy)
        validation_accuracies.append(validation_accuracy)
        validation_f1_scores.append(validation_f1)

    mean_train_accuracy = float(np.mean(train_accuracies))
    mean_validation_accuracy = float(
        np.mean(validation_accuracies)
    )

    # Positive train-validation gap, expressed in percentage points.
    accuracy_gap_pct = max(
        0.0,
        (mean_train_accuracy - mean_validation_accuracy) * 100,
    )

    return {
        "mean_train_accuracy": mean_train_accuracy,
        "mean_cv_accuracy": mean_validation_accuracy,
        "mean_cv_f1": float(np.mean(validation_f1_scores)),
        "std_cv_f1": float(np.std(validation_f1_scores)),
        "accuracy_gap_pct": accuracy_gap_pct,
    }


# --------------------------------------------------
# 7. BASELINE COMPARISON
# --------------------------------------------------

def run_baseline_comparison(
    X, y, numeric, categorical, cv, random_state
):
    baseline_estimators = {
        "LogisticRegression": LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        "DecisionTree": DecisionTreeClassifier(
            random_state=random_state,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=N_JOBS,
        ),
        "SVC": SVC(),
        "GaussianNB": GaussianNB(),
    }

    rows = []

    for name, estimator in baseline_estimators.items():
        pipeline = make_pipeline(
            estimator,
            "standard",
            numeric,
            categorical,
        )

        result = evaluate_cv(pipeline, X, y, cv)

        rows.append({
            "model": name,
            "cv_accuracy": result["mean_cv_accuracy"],
            "cv_f1_mean": result["mean_cv_f1"],
            "cv_f1_std": result["std_cv_f1"],
            "accuracy_gap_pct": result["accuracy_gap_pct"],
        })

    output_path = (
        RESULTS_DIR / "sprint2_baseline_comparison.csv"
    )

    pd.DataFrame(rows).to_csv(
        output_path,
        index=False,
    )

    return output_path


# --------------------------------------------------
# 8. FEATURE IMPORTANCE AND RFE
# --------------------------------------------------

def run_feature_analysis(
    X, y, numeric, categorical, random_state
):
    rf_pipeline = make_pipeline(
        RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=N_JOBS,
        ),
        "standard",
        numeric,
        categorical,
    )

    rf_pipeline.fit(X, y)

    feature_names = (
        rf_pipeline.named_steps[
            "preprocessor"
        ].get_feature_names_out()
    )

    importances = (
        rf_pipeline.named_steps[
            "model"
        ].feature_importances_
    )

    importance_df = pd.DataFrame({
        "feature": feature_names,
        "importance": importances,
    }).sort_values(
        "importance",
        ascending=False,
    )

    importance_df.to_csv(
        RESULTS_DIR
        / "sprint3_random_forest_feature_importance.csv",
        index=False,
    )

    importance_df.head(20).to_csv(
        RESULTS_DIR / "sprint3_top_20_features.csv",
        index=False,
    )

    transformed = (
        rf_pipeline.named_steps[
            "preprocessor"
        ].transform(X)
    )

    n_select = min(20, transformed.shape[1])

    rfe = RFE(
        LogisticRegression(
            max_iter=2000,
            random_state=random_state,
        ),
        n_features_to_select=n_select,
        step=5,
    )

    rfe.fit(transformed, y)

    pd.DataFrame({
        "feature": feature_names,
        "selected": rfe.support_,
        "ranking": rfe.ranking_,
    }).to_csv(
        RESULTS_DIR / "sprint3_rfe_selected_features.csv",
        index=False,
    )


# --------------------------------------------------
# 9. TRAINING AND PREDICTION TIME MEASUREMENT
# --------------------------------------------------

def measure_training_time(
    pipeline, X, y, repeats
):
    durations = []

    for _ in range(repeats):
        model_copy = clone(pipeline)

        start = time.perf_counter()
        model_copy.fit(X, y)
        durations.append(time.perf_counter() - start)

    return float(np.median(durations))


def measure_prediction_time(
    pipeline, X, n_samples, repeats
):
    sample_count = min(n_samples, len(X))
    sample = X.iloc[:sample_count]

    durations = []

    for _ in range(repeats):
        start = time.perf_counter()
        pipeline.predict(sample)
        elapsed = time.perf_counter() - start

        milliseconds_per_sample = (
            elapsed * 1000 / sample_count
        )

        durations.append(milliseconds_per_sample)

    return float(np.median(durations))


def measure_model_size(pipeline):
    buffer = io.BytesIO()
    joblib.dump(pipeline, buffer)

    size_bytes = len(buffer.getvalue())

    return (
        float(size_bytes),
        float(size_bytes / (1024 * 1024)),
    )


# --------------------------------------------------
# 10. MULTI-CRITERIA MODEL SELECTION
# --------------------------------------------------

def select_champion(comparison_df, selection_config):
    """Select using CV accuracy, accuracy gap, and model costs."""

    max_gap = selection_config["max_accuracy_gap_pct"]
    accuracy_tolerance = (
        selection_config["accuracy_tolerance_pct"]
    )

    weights = selection_config["weights"]

    best_cv_accuracy = comparison_df[
        "cv_accuracy"
    ].max()

    # Accuracy tolerance is measured in percentage points.
    minimum_accuracy = (
        best_cv_accuracy - accuracy_tolerance / 100
    )

    eligible = comparison_df[
        (comparison_df["cv_accuracy"] >= minimum_accuracy)
        & (comparison_df["accuracy_gap_pct"] <= max_gap)
    ].copy()

    fallback_used = False

    if eligible.empty:
        fallback = selection_config[
            "fallback_if_none_eligible"
        ]

        if fallback != "smallest_gap":
            raise ValueError(
                f"Unsupported fallback strategy: {fallback}"
            )

        fallback_used = True

        eligible = comparison_df.copy()

        # Prefer the smallest gap. Break ties using higher CV F1.
        eligible = eligible.sort_values(
            ["accuracy_gap_pct", "cv_f1_mean"],
            ascending=[True, False],
        )

        selected = eligible.iloc[0]

    else:
        cost_columns = {
            "model_size_mb": "model_size_mb",
            "training_time_seconds": "training_time_seconds",
            "prediction_time_ms": "prediction_time_ms",
        }

        weighted_score = pd.Series(
            0.0,
            index=eligible.index,
        )

        for weight_name, column in cost_columns.items():
            values = eligible[column].astype(float)

            minimum = values.min()
            maximum = values.max()

            if np.isclose(minimum, maximum):
                normalized = pd.Series(
                    0.0,
                    index=eligible.index,
                )
            else:
                normalized = (
                    (values - minimum)
                    / (maximum - minimum)
                )

            weighted_score += (
                normalized * weights[weight_name]
            )

        eligible["selection_cost_score"] = weighted_score
        print("Eligible columns:", eligible.columns.tolist())
        print(eligible.head())

        eligible = eligible.sort_values(
            ["selection_cost_score", "best_cv_f1"],
            ascending=[True, False],
        )

        selected = eligible.iloc[0]

    return (
        str(selected["model"]),
        eligible,
        fallback_used,
    )


# --------------------------------------------------
# 11. MAIN MODEL BUILDING PROCESS
# --------------------------------------------------

def main():
    config = load_config()

    random_state = config["random_state"]
    n_trials = config["n_trials"]
    n_splits = config["cv_folds"]
    experiment_name = config["experiment_name"]

    selection_config = config["selection"]
    measurement_config = config["measurement"]

    X, y = load_training_data()

    numeric, categorical = get_feature_columns(X)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if not REQUIREMENTS_PATH.exists():
        raise FileNotFoundError(
            "requirements.txt is missing. "
            "Create it before running model building."
        )

    cv = StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )

    # Baseline comparison.
    run_baseline_comparison(
        X, y, numeric, categorical, cv, random_state
    )

    # Feature analysis.
    run_feature_analysis(
        X, y, numeric, categorical, random_state
    )

    # MLflow setup.
    mlflow.set_tracking_uri(
        f"sqlite:///{TRACKING_DB}"
    )

    mlflow.set_experiment(experiment_name)

    comparison_rows = []
    best_pipelines = {}
    tuning_results = {}

    # --------------------------------------------------
    # Tune each model separately.
    # --------------------------------------------------

    for name in MODEL_NAMES:
        print(f"\nTuning {name} ({n_trials} trials)")

        model_id = MODEL_ID_MAPPING[name]

        def objective(trial):
            scaler_name = trial.suggest_categorical(
                "scaler",
                SCALER_OPTIONS,
            )

            estimator = suggest_model(
                trial,
                name,
                random_state,
            )

            pipeline = make_pipeline(
                estimator,
                scaler_name,
                numeric,
                categorical,
            )

            cv_result = evaluate_cv(
                pipeline,
                X,
                y,
                cv,
            )
            trial.set_user_attr("cv_f1",cv_result["mean_cv_f1"],)

            cv_f1 = cv_result["mean_cv_f1"]
            accuracy_gap = cv_result["accuracy_gap_pct"]

            trial.set_user_attr(
                "cv_accuracy",
                cv_result["mean_cv_accuracy"],
            )

            trial.set_user_attr(
                "train_accuracy",
                cv_result["mean_train_accuracy"],
            )

            trial.set_user_attr(
                "accuracy_gap_pct",
                accuracy_gap,
            )

            # Penalize overfitting during hyperparameter search.
            if selection_config["gap_penalty_in_search"]:
                penalty = (
                    selection_config["gap_penalty_weight"]
                    * accuracy_gap
                    / 100
                )
            else:
                penalty = 0.0

            return float(cv_f1 - penalty)

        study = optuna.create_study(
            direction="maximize",
            study_name=f"{name}_Optimization",
            sampler=optuna.samplers.TPESampler(
                seed=random_state
            ),
        )

        tuning_start = time.perf_counter()

        study.optimize(
            objective,
            n_trials=n_trials,
            show_progress_bar=False,
        )

        tuning_time = (
            time.perf_counter() - tuning_start
        )

        best_trial = study.best_trial
        best_params = dict(study.best_params)

        scaler_name = best_params.pop("scaler")

        estimator = build_best_model(
            name,
            best_params,
            random_state,
        )

        pipeline = make_pipeline(
            estimator,
            scaler_name,
            numeric,
            categorical,
        )

        # Measure training time using repeated training-only runs.
        training_time = measure_training_time(
            pipeline,
            X,
            y,
            measurement_config["training_time_repeats"],
        )

        # Fit the final pipeline on all training data.
        pipeline.fit(X, y)

        train_predictions = pipeline.predict(X)

        train_metrics = calculate_metrics(
            y,
            train_predictions,
        )

        # Measure prediction latency using training data only.
        prediction_time_ms = measure_prediction_time(
            pipeline,
            X,
            measurement_config["prediction_n_samples"],
            measurement_config["prediction_repeats"],
        )

        model_size_bytes, model_size_mb = (
            measure_model_size(pipeline)
        )

        cv_accuracy = float(
            best_trial.user_attrs["cv_accuracy"]
        )

        cv_train_accuracy = float(
            best_trial.user_attrs["train_accuracy"]
        )

        accuracy_gap_pct = float(
            best_trial.user_attrs["accuracy_gap_pct"]
        )

        cv_f1 = float(
            best_trial.user_attrs.get(
                "cv_f1",
                best_trial.value
                + (
                    selection_config["gap_penalty_weight"]
                    * accuracy_gap_pct / 100
                    if selection_config["gap_penalty_in_search"]
                    else 0.0
                ),
            )
        )

        # --------------------------------------------------
        # Save local artifacts for this model.
        # --------------------------------------------------

        artifact_dir = ARTIFACTS_DIR / name
        artifact_dir.mkdir(parents=True, exist_ok=True)

        model_path = (
            artifact_dir / f"{name}_pipeline.pkl"
        )

        joblib.dump(pipeline, model_path)

        best_parameters = {
            **best_params,
            "scaler": scaler_name,
        }

        model_metrics = {
            "algorithm": name,
            "best_cv_f1": cv_f1,
            "cv_accuracy": cv_accuracy,
            "cv_train_accuracy": cv_train_accuracy,
            "accuracy_gap_pct": accuracy_gap_pct,
            "best_scaler": scaler_name,
            "train_metrics": train_metrics,
            "training_time_seconds": training_time,
            "prediction_time_ms": prediction_time_ms,
            "model_size_bytes": model_size_bytes,
            "model_size_mb": model_size_mb,
            "tuning_time_seconds": tuning_time,
        }

        (artifact_dir / "best_parameters.json").write_text(
            json.dumps(
                best_parameters,
                indent=4,
                default=str,
            ),
            encoding="utf-8",
        )

        (artifact_dir / "model_metrics.json").write_text(
            json.dumps(
                model_metrics,
                indent=4,
                default=str,
            ),
            encoding="utf-8",
        )

        pd.DataFrame({
            "actual": y.reset_index(drop=True),
            "predicted": pd.Series(train_predictions),
        }).to_csv(
            artifact_dir / "training_predictions.csv",
            index=False,
        )

        study.trials_dataframe().to_csv(
            artifact_dir / "optuna_trials.csv",
            index=False,
        )

        # --------------------------------------------------
        # Log this model's artifacts to MLflow.
        # --------------------------------------------------

        with mlflow.start_run(run_name=name):
            mlflow.log_param("algorithm", name)
            mlflow.log_param("model_id", model_id)
            mlflow.log_param("best_scaler_name", scaler_name)
            mlflow.log_param("n_trials", n_trials)
            mlflow.log_param("cv_folds", n_splits)

            mlflow.log_params({
                f"best_{key}": str(value)
                for key, value in best_parameters.items()
            })

            mlflow.log_metric("model_id", float(model_id))
            mlflow.log_metric("best_cv_f1", cv_f1)
            mlflow.log_metric("cv_accuracy", cv_accuracy)
            mlflow.log_metric(
                "cv_train_accuracy",
                cv_train_accuracy,
            )
            mlflow.log_metric(
                "accuracy_gap_pct",
                accuracy_gap_pct,
            )
            mlflow.log_metric(
                "train_accuracy",
                train_metrics["accuracy"],
            )
            mlflow.log_metric(
                "train_f1",
                train_metrics["f1_score"],
            )
            mlflow.log_metric(
                "training_time_seconds",
                training_time,
            )
            mlflow.log_metric(
                "prediction_time_ms",
                prediction_time_ms,
            )
            mlflow.log_metric(
                "model_size_bytes",
                model_size_bytes,
            )
            mlflow.log_metric(
                "model_size_mb",
                model_size_mb,
            )
            mlflow.log_metric(
                "tuning_time_seconds",
                tuning_time,
            )

            mlflow.log_artifacts(
                str(artifact_dir),
                artifact_path=f"{name}_outputs",
            )

            mlflow.log_artifact(
                str(REQUIREMENTS_PATH),
                artifact_path="project_files",
            )

            for shared_file in RESULTS_DIR.glob("sprint*.csv"):
                mlflow.log_artifact(
                    str(shared_file),
                    artifact_path="shared_analysis",
                )

        mlflow.sklearn.log_model(
           pipeline,
           name=f"{name.lower()}_pipeline",
           skops_trusted_types=["numpy.dtype","sklearn.tree._tree.Tree",],)
        # Keep the fitted model and its results.
        best_pipelines[name] = pipeline

        tuning_results[name] = {
            "best_params": best_parameters,
            "best_cv_f1": cv_f1,
        }

        comparison_rows.append({
            "model": name,
            "model_id": model_id,
            "best_scaler": scaler_name,
            "best_cv_f1": cv_f1,
            "cv_accuracy": cv_accuracy,
            "cv_train_accuracy": cv_train_accuracy,
            "accuracy_gap_pct": accuracy_gap_pct,
            "train_accuracy": train_metrics["accuracy"],
            "train_precision": train_metrics["precision"],
            "train_recall": train_metrics["recall"],
            "train_f1": train_metrics["f1_score"],
            "training_time_seconds": training_time,
            "prediction_time_ms": prediction_time_ms,
            "model_size_bytes": model_size_bytes,
            "model_size_mb": model_size_mb,
            "tuning_time_seconds": tuning_time,
        })

        print(
            f"{name}: CV F1={cv_f1:.4f}, "
            f"CV accuracy={cv_accuracy:.4f}, "
            f"accuracy gap={accuracy_gap_pct:.2f}%"
        )

    # --------------------------------------------------
    # 12. SAVE MODEL COMPARISON
    # --------------------------------------------------

    comparison_df = pd.DataFrame(comparison_rows)

    comparison_path = (
        RESULTS_DIR / "optuna_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False,
    )

    # --------------------------------------------------
    # 13. SELECT CHAMPION USING CONFIGURED RULES
    # --------------------------------------------------

    best_name, eligible_models, fallback_used = (
        select_champion(
            comparison_df,
            selection_config,
        )
    )

    best_path = (
        MODELS_DIR / "best_disaster_model.pkl"
    )

    best_pipeline = best_pipelines[best_name]

    joblib.dump(best_pipeline, best_path)

    selected_row = comparison_df[
        comparison_df["model"] == best_name
    ].iloc[0]

    best_model_info = {
        "best_model": best_name,
        "target": TARGET,
        "selection_method": "Multi-criteria selection",
        "selection_metric": (
            "CV accuracy eligibility, accuracy gap, "
            "model size, training time, prediction time"
        ),
        "best_cv_f1": float(selected_row["best_cv_f1"]),
        "cv_accuracy": float(selected_row["cv_accuracy"]),
        "accuracy_gap_pct": float(
            selected_row["accuracy_gap_pct"]
        ),
        "training_time_seconds": float(
            selected_row["training_time_seconds"]
        ),
        "prediction_time_ms": float(
            selected_row["prediction_time_ms"]
        ),
        "model_size_mb": float(
            selected_row["model_size_mb"]
        ),
        "fallback_used": fallback_used,
        "best_params": tuning_results[best_name]["best_params"],
        "numeric_features": numeric,
        "categorical_features": categorical,
        "selection_configuration": selection_config,
    }

    info_path = RESULTS_DIR / "best_model_info.json"

    info_path.write_text(
        json.dumps(
            best_model_info,
            indent=4,
            default=str,
        ),
        encoding="utf-8",
    )

    # --------------------------------------------------
    # 14. LOG CHAMPION SELECTION TO MLFLOW
    # --------------------------------------------------

    with mlflow.start_run(
        run_name="Multi_Criteria_Champion_Selection"
    ):
        mlflow.log_param(
            "selected_algorithm",
            best_name,
        )

        mlflow.log_param(
            "selection_method",
            "multi_criteria",
        )

        mlflow.log_param(
            "fallback_used",
            fallback_used,
        )

        mlflow.log_metric(
            "selected_cv_f1",
            float(selected_row["best_cv_f1"]),
        )

        mlflow.log_metric(
            "selected_cv_accuracy",
            float(selected_row["cv_accuracy"]),
        )

        mlflow.log_metric(
            "selected_accuracy_gap_pct",
            float(selected_row["accuracy_gap_pct"]),
        )

        mlflow.log_artifact(str(comparison_path))
        mlflow.log_artifact(str(info_path))

        mlflow.sklearn.log_model(best_pipeline,name="best_disaster_prediction_pipeline",
        skops_trusted_types=["numpy.dtype","sklearn.tree._tree.Tree",],
)

    # --------------------------------------------------
    # 15. FINAL SUMMARY
    # --------------------------------------------------

    print("\nModel comparison saved:")
    print(comparison_path)

    print("\nSelected champion model:", best_name)
    print("Fallback used:", fallback_used)
    print("Saved model:", best_path)
    print("Saved model information:", info_path)

    print("\nModel building completed.")
    print(
        "The held-out test dataset was not used "
        "during model tuning or selection."
    )


if __name__ == "__main__":
    main()
