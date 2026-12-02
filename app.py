from datetime import date

from src.feature_engineering import prepare_features



"""
Streamlit serving application for the DisasterWatch AI MLOps Pipeline.

Features:
- Live major-disaster prediction.
- Production inference logging.
- Model lineage and evaluation metrics.
- Data drift monitoring dashboard.
"""

from datetime import date
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

from src.feature_engineering import prepare_features

from src.monitor_drift import (
    FEATURE_COLUMNS,
    INFERENCE_LOG_PATH,
    REFERENCE_DATA_PATH,
    analyze_drift,
    load_inference_logs,
    log_inference,
)


# =========================================================
# 1. PROJECT PATHS
# =========================================================

PROJECT_DIR = Path(__file__).resolve().parent

MODEL_PATH = PROJECT_DIR / "models" / "best_disaster_model.pkl"
MODEL_INFO_PATH = PROJECT_DIR / "results" / "best_model_info.json"
EVALUATION_PATH = PROJECT_DIR / "results" / "final_test_evaluation.csv"
COMPARISON_PATH = PROJECT_DIR / "results" / "optuna_model_comparison.csv"


# =========================================================
# 2. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="DisasterWatch AI",
    page_icon="🌍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# =========================================================
# 3. LOAD MODEL AND PROJECT DATA
# =========================================================

@st.cache_resource
def load_champion_model():
    """Load the saved champion model."""

    if not MODEL_PATH.exists():
        return None

    return joblib.load(MODEL_PATH)


@st.cache_data
def load_reference_data():
    """Load the engineered training reference dataset."""

    if not REFERENCE_DATA_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(REFERENCE_DATA_PATH)


@st.cache_data
def load_model_info():
    """Load champion model metadata."""

    if not MODEL_INFO_PATH.exists():
        return None

    with open(MODEL_INFO_PATH, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_data
def load_evaluation_results():
    """Load final model evaluation results."""

    if not EVALUATION_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(EVALUATION_PATH)


@st.cache_data
def load_model_comparison():
    """Load model comparison results."""

    if not COMPARISON_PATH.exists():
        return pd.DataFrame()

    return pd.read_csv(COMPARISON_PATH)


def display_label(value):
    """Convert feature names into readable labels."""

    return str(value).replace("_", " ").title()


model = load_champion_model()
reference_df = load_reference_data()
model_info = load_model_info()
evaluation_df = load_evaluation_results()
comparison_df = load_model_comparison()


# =========================================================
# 4. SIDEBAR: MODEL INFORMATION
# =========================================================

with st.sidebar:

    st.title("DisasterWatch AI")

    st.caption("Disaster Prediction & Monitoring Platform")

    st.divider()

    st.subheader("Active Champion")

    if model is not None:

        st.success("Champion model loaded successfully")

        st.caption("Model: Decision Tree")
        st.caption("Artifact: best_disaster_model.pkl")

        if model_info:
            with st.expander("Model Information"):
                st.json(model_info)

    else:

        st.error("Champion model not found.")

        st.caption(f"Expected: {MODEL_PATH}")

    st.divider()

    st.subheader("Live Monitoring")

    log_df = load_inference_logs(INFERENCE_LOG_PATH)

    st.metric(
        "Logged Inferences",
        len(log_df),
    )

    st.caption("Powered by DVC, MLflow, Optuna and Streamlit")


# =========================================================
# 5. APPLICATION TABS
# =========================================================

tab_predict, tab_metrics, tab_monitoring = st.tabs([
    "Live Inference",
    "Model Lineage & Metrics",
    "Data Drift & Monitoring",
])


# =========================================================
# TAB 1: LIVE DISASTER PREDICTION
# =========================================================

with tab_predict:

    st.header("Major Disaster Prediction")

    st.write(
        "Enter disaster event details to predict whether "
        "the event is classified as a major disaster."
    )

    if model is None:

        st.error(
            f"Champion model not found at {MODEL_PATH}. "
            "Check your saved model file."
        )

        st.stop()

    if reference_df.empty:

        st.error(
            "Reference training data not found. "
            "Expected data/processed/X_train.csv."
        )

        st.stop()

    with st.form("disaster_prediction_form"):

        st.subheader("Disaster Event Details")

        col1, col2 = st.columns(2)

        # ---------------------------------------------
        # COLUMN 1
        # ---------------------------------------------

        with col1:

            disaster_types = sorted(
                reference_df["disaster_type"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            disaster_type = st.selectbox(
                "Disaster Type",
                options=disaster_types,
            )

            locations = sorted(
                reference_df["location"]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )

            location = st.selectbox(
                "Location",
                options=locations,
            )

            latitude = st.number_input(
                "Latitude",
                min_value=-90.0,
                max_value=90.0,
                value=float(reference_df["latitude"].median()),
                format="%.6f",
            )

            longitude = st.number_input(
                "Longitude",
                min_value=-180.0,
                max_value=180.0,
                value=float(reference_df["longitude"].median()),
                format="%.6f",
            )

            event_date = st.date_input(
                "Disaster Date",
                value=date(2025, 1, 1),
                min_value=date(2000, 1, 1),
                max_value=date.today(),
            )

        # ---------------------------------------------
        # COLUMN 2
        # ---------------------------------------------

        with col2:

            affected_population = st.number_input(
                "Affected Population",
                min_value=0,
                value=int(reference_df["affected_population"].median()),
                step=1,
            )

            estimated_economic_loss_usd = st.number_input(
                "Estimated Economic Loss (USD)",
                min_value=0.0,
                value=float(
                    reference_df["estimated_economic_loss_usd"].median()
                ),
                step=1000.0,
            )

            response_time_hours = st.number_input(
                "Response Time (Hours)",
                min_value=0.0,
                value=float(
                    reference_df["response_time_hours"].median()
                ),
                step=0.1,
            )

            aid_provided = st.selectbox(
                "Aid Provided",
                options=["Yes", "No"],
            )

            infrastructure_damage_index = st.slider(
                "Infrastructure Damage Index",
                min_value=0.0,
                max_value=1.0,
                value=float(
                    reference_df["infrastructure_damage_index"].median()
                ),
                step=0.01,
            )

        predict_button = st.form_submit_button(
            "Predict Major Disaster",
            type="primary",
        )

    # ---------------------------------------------
    # PREDICTION
    # ---------------------------------------------

    if predict_button:

        try:

            # Original input format
            raw_input = pd.DataFrame([{
                "disaster_type": disaster_type,
                "location": location,
                "latitude": latitude,
                "longitude": longitude,
                "date": str(event_date),
                "affected_population": affected_population,
                "estimated_economic_loss_usd": estimated_economic_loss_usd,
                "response_time_hours": response_time_hours,
                "aid_provided": aid_provided,
                "infrastructure_damage_index": infrastructure_damage_index,
            }])

            # Apply the same feature engineering used during training
            input_data = prepare_features(raw_input)

            # Match the exact training feature order
            input_data = input_data[FEATURE_COLUMNS]

            # Generate prediction
            prediction = int(model.predict(input_data)[0])

            major_probability = None

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                classes = list(model.classes_)

                if 1 in classes:

                    major_index = classes.index(1)

                    major_probability = float(
                        probabilities[major_index]
                    )

            # Log engineered input features
            log_inference(
                input_df=input_data,
                prediction=prediction,
                major_probability=major_probability,
            )

            st.divider()

            if prediction == 1:

                st.error(
                    "Prediction: MAJOR DISASTER"
                )

            else:

                st.success(
                    "Prediction: NOT A MAJOR DISASTER"
                )

            if major_probability is not None:

                st.metric(
                    "Major Disaster Probability",
                    f"{major_probability * 100:.2f}%",
                )

                probability_df = pd.DataFrame({
                    "Class": [
                        "Not a Major Disaster",
                        "Major Disaster",
                    ],
                    "Probability": [
                        1 - major_probability,
                        major_probability,
                    ],
                })

                st.subheader("Prediction Probability")

                st.bar_chart(
                    probability_df.set_index("Class")
                )

            st.success("Inference successfully logged.")

            with st.expander("View Engineered Input Features"):

                st.dataframe(
                    input_data,
                    use_container_width=True,
                )

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =========================================================
# TAB 2: MODEL LINEAGE & METRICS
# =========================================================

with tab_metrics:

    st.header("Model Lineage & Evaluation")

    st.write(
        "View the selected champion model and the evaluation "
        "results from the DisasterWatch AI training pipeline."
    )

    st.subheader("Champion Model")

    if model_info is not None:

        st.json(model_info)

    else:

        st.info("Model information file is not available.")

    st.divider()

    st.subheader("Final Test Evaluation")

    if not evaluation_df.empty:

        st.dataframe(
            evaluation_df,
            use_container_width=True,
        )

    else:

        st.info("Final test evaluation file is not available.")

    st.divider()

    st.subheader("Model Comparison")

    if not comparison_df.empty:

        st.dataframe(
            comparison_df,
            use_container_width=True,
        )

    else:

        st.info("Model comparison file is not available.")


# =========================================================
# TAB 3: DATA DRIFT & MONITORING
# =========================================================

with tab_monitoring:

    st.header("Production Data Drift Monitoring")

    st.write(
        "Compare production disaster-event inputs against "
        "the original training reference dataset."
    )

    st.caption(
        "Numeric features: Kolmogorov-Smirnov two-sample test. "
        "Categorical features: distribution comparison."
    )

    col1, col2 = st.columns([1, 4])

    with col1:

        run_check = st.button(
            "Run Drift Check",
            type="primary",
        )

    log_df = load_inference_logs(INFERENCE_LOG_PATH)

    if not log_df.empty:

        st.metric(
            "Production Records",
            len(log_df),
        )

        if run_check or len(log_df) >= 5:

            if reference_df.empty:

                st.error("Reference training data is unavailable.")

            else:

                try:

                    report = analyze_drift(
                        reference_df=reference_df,
                        current_df=log_df,
                    )

                    st.divider()

                    if report["dataset_drift_detected"]:

                        st.error("DRIFT DETECTED")

                    else:

                        st.success("HEALTHY DISTRIBUTION")

                    metric1, metric2, metric3 = st.columns(3)

                    metric1.metric(
                        "Drifted Features",
                        report["drifted_features"],
                    )

                    metric2.metric(
                        "Total Features",
                        report["total_features"],
                    )

                    metric3.metric(
                        "Drift Share",
                        f'{report["drift_share_pct"]:.2f}%',
                    )

                    st.subheader("Feature-Level Drift Report")

                    feature_reports = report.get("features", {})

                    drift_rows = []

                    for feature, details in feature_reports.items():

                        drift_rows.append({
                            "Feature": feature,
                            "Status": (
                                "DRIFT"
                                if details.get("drift_detected", False)
                                else "HEALTHY"
                            ),
                            **details,
                        })

                    if drift_rows:

                        drift_table = pd.DataFrame(drift_rows)

                        st.dataframe(
                            drift_table,
                            use_container_width=True,
                        )

                    with st.expander("View Complete Drift Report"):

                        st.json(report)

                except Exception as error:

                    st.error(
                        f"Drift analysis failed: {error}"
                    )

        else:

            st.info(
                "At least 5 inference records are needed "
                "for the automatic drift check. "
                "You can also run a check manually."
            )

        with st.expander("Recent Production Inference Logs"):

            st.dataframe(
                log_df.tail(10),
                use_container_width=True,
            )

    else:

        st.info(
            "No production predictions have been logged yet. "
            "Go to Live Inference and submit a disaster event "
            "to start collecting inference records."
        )
