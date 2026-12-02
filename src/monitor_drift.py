
"""Data drift monitoring for the DisasterWatch AI project.

Compares production inference inputs with the training feature baseline.
Numerical features use the Kolmogorov-Smirnov two-sample test; categorical
features use total variation distance between category distributions.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp


# Resolve paths from the project root, not from the shell's current directory.
PROJECT_DIR = Path(__file__).resolve().parents[1]
REFERENCE_DATA_PATH = PROJECT_DIR / "data" / "processed" / "X_train.csv"
INFERENCE_LOG_PATH = PROJECT_DIR / "results" / "inference_logs.csv"
REPORTS_DIR = PROJECT_DIR / "reports"
DRIFT_JSON_PATH = REPORTS_DIR / "drift_report.json"
DRIFT_HTML_PATH = REPORTS_DIR / "drift_report.html"
DRIFT_ALERT_MD_PATH = REPORTS_DIR / "drift_alert.md"

FEATURE_COLUMNS = [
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

NUMERIC_FEATURES = [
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
CATEGORICAL_FEATURES = ["disaster_type", "location"]

LOG_COLUMNS = [
    "timestamp",
    *FEATURE_COLUMNS,
    "predicted_class",
    "major_probability",
]


def _as_path(path: Path | str) -> Path:
    return Path(path)


def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> pd.DataFrame:
    """Load inference logs and return the canonical column layout."""
    log_path = _as_path(log_path)
    if not log_path.exists() or log_path.stat().st_size == 0:
        return pd.DataFrame(columns=LOG_COLUMNS)

    try:
        df = pd.read_csv(log_path)
    except (OSError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        raise ValueError(f"Could not read inference log {log_path}: {exc}") from exc

    for column in LOG_COLUMNS:
        if column not in df.columns:
            df[column] = np.nan
    return df[LOG_COLUMNS]


def log_inference(
    input_df: pd.DataFrame,
    prediction: int,
    major_probability: Optional[float] = None,
    log_path: Path = INFERENCE_LOG_PATH,
) -> None:
    """Append one DisasterWatch prediction and its 13 input features to CSV."""
    missing = [col for col in FEATURE_COLUMNS if col not in input_df.columns]
    if missing:
        raise ValueError(f"Inference input is missing required features: {missing}")
    if input_df.empty:
        raise ValueError("input_df must contain at least one row")

    log_path = _as_path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    source_row = input_df.iloc[0]
    row = {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        **{col: source_row[col] for col in FEATURE_COLUMNS},
        "predicted_class": int(prediction),
        "major_probability": (
            float(major_probability) if major_probability is not None else np.nan
        ),
    }
    write_header = not log_path.exists() or log_path.stat().st_size == 0
    pd.DataFrame([row], columns=LOG_COLUMNS).to_csv(
        log_path, mode="a", index=False, header=write_header
    )


def generate_sample_inferences(
    n_samples: int = 50,
    drift: bool = False,
    log_path: Path = INFERENCE_LOG_PATH,
    reference_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """Generate clearly synthetic demo logs by sampling the training features.

    This is for testing/demo only. It does not represent real production traffic.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1")
    if reference_df is None:
        if not REFERENCE_DATA_PATH.exists():
            raise FileNotFoundError(
                f"Training reference data not found: {REFERENCE_DATA_PATH}"
            )
        reference_df = pd.read_csv(REFERENCE_DATA_PATH)

    missing = [col for col in FEATURE_COLUMNS if col not in reference_df.columns]
    if missing:
        raise ValueError(f"Reference data is missing required features: {missing}")
    if reference_df.empty:
        raise ValueError("Reference training data is empty")

    rng = np.random.default_rng(42)
    sample = reference_df[FEATURE_COLUMNS].sample(
        n=n_samples, replace=True, random_state=42
    ).reset_index(drop=True)

    if drift:
        # Shift numerical values by two training standard deviations.
        for col in NUMERIC_FEATURES:
            values = pd.to_numeric(reference_df[col], errors="coerce").dropna()
            if not values.empty:
                std = float(values.std())
                if np.isfinite(std) and std > 0:
                    sample[col] = pd.to_numeric(sample[col], errors="coerce") + 2.0 * std

    sample.insert(
        0,
        "timestamp",
        [dt.datetime.now(dt.timezone.utc).isoformat() for _ in range(n_samples)],
    )
    sample["predicted_class"] = rng.integers(0, 2, size=n_samples)
    sample["major_probability"] = np.round(rng.uniform(0.5, 1.0, size=n_samples), 4)
    sample = sample[LOG_COLUMNS]

    log_path = _as_path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(log_path, index=False)
    print(
        f"Generated {n_samples} SYNTHETIC demo inference records "
        f"(drift={drift}) at: {log_path}"
    )
    return sample


def _numeric_feature_report(
    reference: pd.Series, current: pd.Series, p_value_threshold: float
) -> dict:
    ref_values = pd.to_numeric(reference, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna().to_numpy()
    cur_values = pd.to_numeric(current, errors="coerce").replace(
        [np.inf, -np.inf], np.nan
    ).dropna().to_numpy()

    if len(ref_values) == 0 or len(cur_values) == 0:
        return {"drift_detected": False, "status": "insufficient_data", "method": "KS"}

    ks_stat, p_value = ks_2samp(ref_values, cur_values)
    return {
        "drift_detected": bool(p_value < p_value_threshold),
        "status": "ok",
        "method": "Kolmogorov-Smirnov",
        "p_value": float(p_value),
        "ks_statistic": float(ks_stat),
        "threshold": float(p_value_threshold),
        "reference_mean": float(np.mean(ref_values)),
        "reference_std": float(np.std(ref_values)),
        "current_mean": float(np.mean(cur_values)),
        "current_std": float(np.std(cur_values)),
        "mean_shift": float(np.mean(cur_values) - np.mean(ref_values)),
        "reference_count": int(len(ref_values)),
        "current_count": int(len(cur_values)),
    }


def _categorical_feature_report(
    reference: pd.Series, current: pd.Series, categorical_threshold: float
) -> dict:
    ref = reference.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    cur = current.fillna("__MISSING__").astype(str).value_counts(normalize=True)
    if ref.empty or cur.empty:
        return {
            "drift_detected": False,
            "status": "insufficient_data",
            "method": "total_variation_distance",
        }

    categories = sorted(set(ref.index).union(cur.index))
    ref_dist = ref.reindex(categories, fill_value=0.0)
    cur_dist = cur.reindex(categories, fill_value=0.0)
    distance = float(0.5 * np.abs(ref_dist - cur_dist).sum())
    return {
        "drift_detected": bool(distance >= categorical_threshold),
        "status": "ok",
        "method": "total_variation_distance",
        "distance": distance,
        "threshold": float(categorical_threshold),
        "reference_categories": int(len(ref)),
        "current_categories": int(len(cur)),
    }


def analyze_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = 0.05,
    dataset_drift_threshold: float = 0.5,
    categorical_drift_threshold: float = 0.1,
) -> dict:
    """Compare all 13 DisasterWatch input features with the training baseline."""
    if reference_df.empty or current_df.empty:
        raise ValueError("Reference data and current inference data must not be empty")
    if not 0 < p_value_threshold < 1:
        raise ValueError("p_value_threshold must be between 0 and 1")
    if not 0 <= dataset_drift_threshold <= 1:
        raise ValueError("dataset_drift_threshold must be between 0 and 1")

    missing_ref = [c for c in FEATURE_COLUMNS if c not in reference_df.columns]
    missing_cur = [c for c in FEATURE_COLUMNS if c not in current_df.columns]
    if missing_ref or missing_cur:
        raise ValueError(
            f"Missing features. Reference: {missing_ref}; current logs: {missing_cur}"
        )

    feature_reports = {}
    drifted_count = 0
    for column in FEATURE_COLUMNS:
        if column in NUMERIC_FEATURES:
            result = _numeric_feature_report(
                reference_df[column], current_df[column], p_value_threshold
            )
        else:
            result = _categorical_feature_report(
                reference_df[column], current_df[column], categorical_drift_threshold
            )
        feature_reports[column] = result
        if result["status"] == "ok" and result["drift_detected"]:
            drifted_count += 1

    tested_features = sum(item["status"] == "ok" for item in feature_reports.values())
    drift_share = drifted_count / tested_features if tested_features else 0.0
    dataset_drift = bool(tested_features and drift_share >= dataset_drift_threshold)

    return {
        "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(),
        "reference_samples": int(len(reference_df)),
        "current_samples": int(len(current_df)),
        "total_features": int(tested_features),
        "drifted_features": int(drifted_count),
        "drift_share_pct": round(drift_share * 100, 2),
        "dataset_drift_detected": dataset_drift,
        "dataset_drift_threshold_pct": round(dataset_drift_threshold * 100, 2),
        "features": feature_reports,
    }


def render_html_report(report: dict, output_path: Path = DRIFT_HTML_PATH) -> None:
    """Write a standalone HTML drift report."""
    output_path = _as_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    drifted = report["dataset_drift_detected"]
    status = "DRIFT DETECTED" if drifted else "DISTRIBUTION HEALTHY"
    status_color = "#dc2626" if drifted else "#15803d"

    cards = []
    for feature, item in report["features"].items():
        if item["status"] != "ok":
            detail = "Not enough valid data to test this feature."
        elif item["method"] == "Kolmogorov-Smirnov":
            detail = (
                f"p-value: {item['p_value']:.5f} | KS statistic: "
                f"{item['ks_statistic']:.4f} | mean shift: {item['mean_shift']:.4f}"
            )
        else:
            detail = (
                f"Total variation distance: {item['distance']:.4f} | "
                f"threshold: {item['threshold']:.4f}"
            )
        feature_status = "DRIFT" if item["drift_detected"] else "PASS"
        cards.append(
            f"<section class='feature'><b>{feature}</b> "
            f"<span>{feature_status}</span><p>{detail}</p></section>"
        )

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DisasterWatch AI - Data Drift Report</title>
<style>
body{{font-family:Arial,sans-serif;background:#f4f6f8;color:#202938;margin:0;padding:24px}}
main{{max-width:900px;margin:auto}}header,.feature{{background:white;padding:18px;border:1px solid #dce2e8;border-radius:9px;margin-bottom:14px}}
.status{{color:white;background:{status_color};padding:7px 12px;border-radius:16px;display:inline-block}}
.feature span{{float:right;font-weight:bold}}.feature p{{color:#536171;margin-bottom:0}}
</style></head><body><main><header>
<h1>DisasterWatch AI - Production Data Drift</h1>
<p>Generated: {report['timestamp']}</p><strong class="status">{status}</strong>
<p>Reference samples: {report['reference_samples']} | Current samples: {report['current_samples']}</p>
<p>Drifted features: {report['drifted_features']} / {report['total_features']} ({report['drift_share_pct']}%)</p>
</header>{''.join(cards)}</main></body></html>"""
    output_path.write_text(html, encoding="utf-8")


def generate_alert_markdown(report: dict, output_path: Path = DRIFT_ALERT_MD_PATH) -> str:
    """Write a Markdown summary suitable for CI logs or an incident report."""
    output_path = _as_path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    title = (
        "# PRODUCTION DATA DRIFT DETECTED"
        if report["dataset_drift_detected"]
        else "# PRODUCTION DATA DISTRIBUTION HEALTHY"
    )
    lines = [
        title,
        "",
        f"- **Timestamp:** `{report['timestamp']}`",
        f"- **Drifted features:** {report['drifted_features']} / {report['total_features']}",
        f"- **Drift share:** {report['drift_share_pct']}%",
        f"- **Reference samples:** {report['reference_samples']}",
        f"- **Current samples:** {report['current_samples']}",
        "",
        "## Feature-level results",
        "",
        "| Feature | Method | Drift | Metric |",
        "|---|---|---|---|",
    ]
    for feature, item in report["features"].items():
        if item["status"] != "ok":
            metric = "Insufficient data"
        elif item["method"] == "Kolmogorov-Smirnov":
            metric = f"p-value={item['p_value']:.5f}; KS={item['ks_statistic']:.4f}"
        else:
            metric = f"distance={item['distance']:.4f}"
        lines.append(
            f"| `{feature}` | {item['method']} | "
            f"{'DRIFT' if item['drift_detected'] else 'PASS'} | {metric} |"
        )
    lines.extend(
        [
            "",
            "## Recommended action",
            "",
            (
                "Review recent production inputs and investigate the affected features. "
                "Retraining should happen only after validation and an approved pipeline run."
                if report["dataset_drift_detected"]
                else "No drift threshold was crossed. Continue monitoring production inputs."
            ),
            "",
        ]
    )
    markdown = "\n".join(lines)
    output_path.write_text(markdown, encoding="utf-8")
    return markdown


def send_drift_alert(report: dict, webhook_url: Optional[str] = None) -> bool:
    """Send a webhook notification only when drift is detected and a URL is set."""
    if not report.get("dataset_drift_detected", False):
        return False
    target_url = webhook_url or os.getenv("ALERT_WEBHOOK_URL") or os.getenv("SLACK_WEBHOOK_URL")
    if not target_url:
        print("Note: No webhook configured; see reports/drift_alert.md for the alert.")
        return False

    import urllib.request

    payload = {
        "text": (
            "[DisasterWatch AI] Production data drift detected: "
            f"{report['drifted_features']}/{report['total_features']} features "
            f"({report['drift_share_pct']}%). Review reports/drift_alert.md."
        )
    }
    request = urllib.request.Request(
        target_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=10) as response:
            return 200 <= response.status < 300
    except Exception as exc:  # Network errors should not crash local monitoring.
        print(f"Warning: Could not deliver drift webhook: {exc}")
        return False


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Monitor DisasterWatch AI production inputs for data drift."
    )
    parser.add_argument("--reference", type=Path, default=REFERENCE_DATA_PATH)
    parser.add_argument("--logs", type=Path, default=INFERENCE_LOG_PATH)
    parser.add_argument(
        "--generate-sample-data", action="store_true",
        help="Overwrite logs with synthetic demo records (not real production data).",
    )
    parser.add_argument(
        "--simulate-drift", action="store_true",
        help="Generate synthetic demo records with shifted numerical features.",
    )
    parser.add_argument("--fail-on-drift", action="store_true")
    parser.add_argument("--webhook-url", type=str, default=None)
    args = parser.parse_args()

    if not args.reference.exists():
        print(f"Error: Training reference data not found: {args.reference}")
        print("Run the existing DVC pipeline first if the processed file is missing.")
        sys.exit(1)

    reference_df = pd.read_csv(args.reference)
    if args.generate_sample_data or args.simulate_drift:
        current_df = generate_sample_inferences(
            n_samples=50,
            drift=args.simulate_drift,
            log_path=args.logs,
            reference_df=reference_df,
        )
    else:
        current_df = load_inference_logs(args.logs)
        if current_df.empty:
            print(
                f"No inference records found at {args.logs}. "
                "Run predictions with log_inference() first, or use "
                "--generate-sample-data for a synthetic demo."
            )
            sys.exit(1)

    report = analyze_drift(reference_df, current_df)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    DRIFT_JSON_PATH.write_text(json.dumps(report, indent=4), encoding="utf-8")
    render_html_report(report, DRIFT_HTML_PATH)
    generate_alert_markdown(report, DRIFT_ALERT_MD_PATH)
    if report["dataset_drift_detected"]:
        send_drift_alert(report, webhook_url=args.webhook_url)

    print("\n=== DisasterWatch AI Data Drift Report ===")
    print(
        f"Status: {'DRIFT DETECTED' if report['dataset_drift_detected'] else 'DISTRIBUTION HEALTHY'}"
    )
    print(
        f"Drifted features: {report['drifted_features']} / "
        f"{report['total_features']} ({report['drift_share_pct']}%)"
    )
    for feature, item in report["features"].items():
        flag = "DRIFT" if item["drift_detected"] else "OK"
        if item["status"] != "ok":
            print(f"  - {feature}: insufficient data")
        elif item["method"] == "Kolmogorov-Smirnov":
            print(
                f"  - {feature}: {flag}, p={item['p_value']:.5f}, "
                f"KS={item['ks_statistic']:.4f}"
            )
        else:
            print(f"  - {feature}: {flag}, distance={item['distance']:.4f}")
    print(f"\nSaved JSON report: {DRIFT_JSON_PATH}")
    print(f"Saved HTML report: {DRIFT_HTML_PATH}")
    print(f"Saved Markdown alert: {DRIFT_ALERT_MD_PATH}")

    if args.fail_on_drift and report["dataset_drift_detected"]:
        print("Quality gate failed: production data drift exceeds the configured threshold.")
        sys.exit(1)


if __name__ == "__main__":
    main()
