"""Train baseline and XGBoost admission mortality models and save evaluation results.

Fits un-rebalanced models (no SMOTE or class weights) so predicted probabilities
reflect true observed mortality rates, evaluates on unseen test patients with
patient-clustered bootstrap confidence intervals, and writes artifacts used
directly by the Streamlit dashboard without re-training.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from src.predictor import (
    CATEGORICAL_COLUMNS,
    DEFAULT_NUMERIC_BOUNDS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
)

PROCESSED_DIR = Path("processed")
ARTIFACTS_DIR = Path("artifacts")
TARGET_COLUMN = "hospital_expire_flag"

INPUT_DISPLAY_NAMES = {
    "age_at_admission": "Age at admission",
    "gender": "Sex",
    "admission_type": "Admission type",
    "admission_location": "Admitted from",
    "insurance": "Insurance",
    "marital_status": "Marital status",
    "language": "Language",
    "arrived_via_ed": "Arrived via ED",
    "ed_hours": "Hours in ED",
    "prev_admissions_count": "Previous admissions",
}


def build_pipelines() -> tuple[Pipeline, Pipeline]:
    """Create preprocessing + model pipelines for Logistic Regression and XGBoost."""
    baseline_pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_COLUMNS),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
        ]
    )
    baseline_pipeline = Pipeline(
        steps=[
            ("preprocessor", baseline_pre),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    xgb_pre = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_COLUMNS),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_COLUMNS,
            ),
        ]
    )
    # Keep scale_pos_weight=1.0 (un-rebalanced) so predicted probabilities stay honest.
    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", xgb_pre),
            (
                "model",
                XGBClassifier(
                    n_estimators=150,
                    max_depth=3,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=1.0,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=1,
                ),
            ),
        ]
    )
    return baseline_pipeline, xgb_pipeline


def bootstrap_patient_auroc(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subject_ids: np.ndarray,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Compute AUROC and 95% confidence interval by resampling whole patients."""
    point_auc = float(roc_auc_score(y_true, y_prob))
    rng = np.random.default_rng(seed)

    # Group row indices per patient so repeated admissions stay together during resampling.
    unique_patients, inverse = np.unique(subject_ids, return_inverse=True)
    patient_rows = [np.where(inverse == i)[0] for i in range(len(unique_patients))]
    n_patients = len(unique_patients)

    boot_aucs: list[float] = []
    for _ in range(n_bootstrap):
        sampled_patients = rng.integers(0, n_patients, size=n_patients)
        idx = np.concatenate([patient_rows[p] for p in sampled_patients])
        y_b = y_true[idx]
        if len(np.unique(y_b)) < 2:
            continue
        boot_aucs.append(float(roc_auc_score(y_b, y_prob[idx])))

    ci_low, ci_high = np.percentile(boot_aucs, [2.5, 97.5])
    return round(point_auc, 4), round(float(ci_low), 4), round(float(ci_high), 4)


def compute_threshold_table(
    y_true: np.ndarray, y_prob: np.ndarray
) -> list[dict[str, float | int]]:
    """Pre-compute caught deaths, missed deaths, and false alarms across thresholds."""
    rows: list[dict[str, float | int]] = []
    thresholds = [round(0.01 * i, 2) for i in range(1, 51)]
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        rows.append(
            {
                "threshold": t,
                "deaths_caught": int(tp),
                "deaths_missed": int(fn),
                "false_alarms": int(fp),
                "true_negatives": int(tn),
                "recall": round(float(recall), 4),
                "precision": round(float(precision), 4),
                "specificity": round(float(specificity), 4),
                "flagged_total": int(tp + fp),
            }
        )
    return rows


def evaluate_model(
    name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subject_ids: np.ndarray,
) -> dict[str, object]:
    """Compute all saved evaluation metrics and curves for one model."""
    auroc, ci_low, ci_high = bootstrap_patient_auroc(y_true, y_prob, subject_ids)
    auprc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    fpr, tpr, _ = roc_curve(y_true, y_prob)
    prec, rec, _ = precision_recall_curve(y_true, y_prob)
    prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=8, strategy="quantile")

    return {
        "name": name,
        "auroc": auroc,
        "auroc_ci_low": ci_low,
        "auroc_ci_high": ci_high,
        "auprc": round(auprc, 4),
        "brier_score": round(brier, 4),
        "roc_curve": {
            "fpr": [round(float(x), 4) for x in fpr],
            "tpr": [round(float(x), 4) for x in tpr],
        },
        "pr_curve": {
            "recall": [round(float(x), 4) for x in rec],
            "precision": [round(float(x), 4) for x in prec],
        },
        "calibration_curve": {
            "mean_predicted_prob": [round(float(x), 4) for x in prob_pred],
            "observed_mortality_rate": [round(float(x), 4) for x in prob_true],
        },
        "threshold_table": compute_threshold_table(y_true, y_prob),
    }


def aggregate_xgb_importance(xgb_pipeline: Pipeline) -> list[dict[str, object]]:
    """Roll one-hot encoded XGBoost feature importances back up to the 10 inputs."""
    pre = xgb_pipeline.named_steps["preprocessor"]
    model = xgb_pipeline.named_steps["model"]
    raw_names = pre.get_feature_names_out()
    importances = model.feature_importances_

    grouped: dict[str, float] = {col: 0.0 for col in FEATURE_COLUMNS}
    for raw_name, imp in zip(raw_names, importances):
        if raw_name.startswith("num__"):
            base_col = raw_name.removeprefix("num__")
            grouped[base_col] += float(imp)
        elif raw_name.startswith("cat__"):
            suffix = raw_name.removeprefix("cat__")
            for cat_col in CATEGORICAL_COLUMNS:
                if suffix.startswith(cat_col + "_"):
                    grouped[cat_col] += float(imp)
                    break

    total = sum(grouped.values()) or 1.0
    rows = [
        {
            "feature": col,
            "label": INPUT_DISPLAY_NAMES[col],
            "importance": round(val / total, 4),
        }
        for col, val in grouped.items()
    ]
    return sorted(rows, key=lambda r: r["importance"], reverse=True)


def main() -> None:
    train_df = pd.read_parquet(PROCESSED_DIR / "train.parquet")
    test_df = pd.read_parquet(PROCESSED_DIR / "test.parquet")

    # Double-check zero patient overlap before fitting.
    assert set(train_df["subject_id"]).isdisjoint(set(test_df["subject_id"]))

    X_train = train_df[FEATURE_COLUMNS]
    y_train = train_df[TARGET_COLUMN].to_numpy()
    X_test = test_df[FEATURE_COLUMNS]
    y_test = test_df[TARGET_COLUMN].to_numpy()
    test_subjects = test_df["subject_id"].to_numpy()

    baseline_pipeline, xgb_pipeline = build_pipelines()
    baseline_pipeline.fit(X_train, y_train)
    xgb_pipeline.fit(X_train, y_train)

    baseline_prob = baseline_pipeline.predict_proba(X_test)[:, 1]
    xgb_prob = xgb_pipeline.predict_proba(X_test)[:, 1]

    # Collect exact training categories so the UI never shows unseen choices.
    allowed_categories = {
        col: sorted(train_df[col].dropna().astype(str).unique().tolist())
        for col in CATEGORICAL_COLUMNS
    }

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "xgb_pipeline": xgb_pipeline,
        "baseline_pipeline": baseline_pipeline,
        "feature_columns": FEATURE_COLUMNS,
        "categorical_columns": CATEGORICAL_COLUMNS,
        "numeric_columns": NUMERIC_COLUMNS,
        "allowed_categories": allowed_categories,
        "numeric_bounds": DEFAULT_NUMERIC_BOUNDS,
        "default_values": {
            "age_at_admission": int(round(train_df["age_at_admission"].median())),
            "gender": train_df["gender"].mode().iloc[0],
            "admission_type": train_df["admission_type"].mode().iloc[0],
            "admission_location": train_df["admission_location"].mode().iloc[0],
            "insurance": train_df["insurance"].mode().iloc[0],
            "marital_status": train_df["marital_status"].mode().iloc[0],
            "language": train_df["language"].mode().iloc[0],
            "arrived_via_ed": "Yes",
            "ed_hours": round(float(train_df.loc[train_df["arrived_via_ed"] == "Yes", "ed_hours"].median()), 1),
            "prev_admissions_count": 0,
        },
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")

    no_skill_auprc = float(y_test.mean())
    xgb_eval = evaluate_model("XGBoost", y_test, xgb_prob, test_subjects)
    base_eval = evaluate_model("Baseline (Logistic Regression)", y_test, baseline_prob, test_subjects)

    eval_results = {
        "dataset_summary": {
            "train_patients": int(train_df["subject_id"].nunique()),
            "train_admissions": len(train_df),
            "train_deaths": int(y_train.sum()),
            "test_patients": int(test_df["subject_id"].nunique()),
            "test_admissions": len(test_df),
            "test_deaths": int(y_test.sum()),
            "no_skill_auprc": round(no_skill_auprc, 4),
        },
        "models": {
            "xgboost": xgb_eval,
            "baseline": base_eval,
        },
        "feature_importance": aggregate_xgb_importance(xgb_pipeline),
    }
    (ARTIFACTS_DIR / "eval_results.json").write_text(
        json.dumps(eval_results, indent=2), encoding="utf-8"
    )

    # Save local test predictions for Step 3 fairness evaluation (git-ignored).
    pred_df = test_df.copy()
    pred_df["xgb_prob"] = xgb_prob
    pred_df["baseline_prob"] = baseline_prob
    pred_df.to_parquet(PROCESSED_DIR / "test_predictions.parquet", index=False)

    print("=== Step 2 Evaluation Summary (Unseen Test Patients) ===")
    print(f"Test set: {len(test_df)} admissions across {test_df['subject_id'].nunique()} patients, {int(y_test.sum())} deaths ({100*no_skill_auprc:.2f}%)")
    print(f"No-skill AUPRC baseline: {no_skill_auprc:.4f}")
    for key in ("baseline", "xgboost"):
        m = eval_results["models"][key]
        t05 = next(r for r in m["threshold_table"] if r["threshold"] == 0.05)
        print(
            f"{m['name']}: AUROC={m['auroc']:.3f} (95% CI {m['auroc_ci_low']:.3f}-{m['auroc_ci_high']:.3f}), "
            f"AUPRC={m['auprc']:.3f}, Brier={m['brier_score']:.4f} | "
            f"@5% cutoff: caught={t05['deaths_caught']}, missed={t05['deaths_missed']}, false_alarms={t05['false_alarms']}"
        )


if __name__ == "__main__":
    main()
