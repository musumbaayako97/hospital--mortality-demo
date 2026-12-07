"""Audit XGBoost mortality risk fairness across sex, age, and ethnic groups.

Reads saved test-set predictions from ``processed/test_predictions.parquet``,
computes subgroup counts, AUROC, mean predicted risk, and thresholded error
rates, flags any group with fewer than 10 deaths as too small to judge, and
writes the fairness summary into ``artifacts/eval_results.json``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score

PROCESSED_DIR = Path("processed")
EVAL_PATH = Path("artifacts/eval_results.json")
MIN_DEATHS_RELIABLE = 10


def assign_age_band(age: float) -> str:
    """Group admission age into the four clinical teaching bands."""
    if age < 45:
        return "18–44"
    if age < 65:
        return "45–64"
    if age < 80:
        return "65–79"
    return "80+"


def summarize_subgroup(
    sub_df: pd.DataFrame, group_name: str, thresholds: list[float]
) -> dict[str, object]:
    """Compute sample sizes, small-sample flag, AUROC, and thresholded rates."""
    y_true = sub_df["hospital_expire_flag"].to_numpy()
    y_prob = sub_df["xgb_prob"].to_numpy()

    n_patients = int(sub_df["subject_id"].nunique())
    n_admissions = int(len(sub_df))
    n_deaths = int(y_true.sum())
    too_small = n_deaths < MIN_DEATHS_RELIABLE

    # AUROC requires at least one death and one survivor.
    auroc = (
        round(float(roc_auc_score(y_true, y_prob)), 4)
        if 0 < n_deaths < n_admissions
        else None
    )

    by_threshold: dict[str, dict[str, float | int]] = {}
    for t in thresholds:
        y_pred = (y_prob >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        recall = tp / (tp + fn) if (tp + fn) > 0 else None
        false_alarm_rate = fp / (fp + tn) if (fp + tn) > 0 else None
        precision = tp / (tp + fp) if (tp + fp) > 0 else None
        by_threshold[f"{t:.2f}"] = {
            "deaths_caught": int(tp),
            "deaths_missed": int(fn),
            "false_alarms": int(fp),
            "true_negatives": int(tn),
            "recall": round(float(recall), 4) if recall is not None else None,
            "false_alarm_rate": (
                round(float(false_alarm_rate), 4)
                if false_alarm_rate is not None
                else None
            ),
            "precision": round(float(precision), 4) if precision is not None else None,
        }

    return {
        "group": group_name,
        "n_patients": n_patients,
        "n_admissions": n_admissions,
        "n_deaths": n_deaths,
        "death_rate": round(n_deaths / n_admissions, 4) if n_admissions > 0 else 0.0,
        "mean_predicted_risk": round(float(np.mean(y_prob)), 4),
        "auroc": auroc,
        "too_small_to_judge": too_small,
        "by_threshold": by_threshold,
    }


def evaluate_axis(
    df: pd.DataFrame, column: str, ordered_labels: list[str], thresholds: list[float]
) -> list[dict[str, object]]:
    """Compute subgroup fairness rows in a fixed display order."""
    present = set(df[column].dropna().astype(str).unique())
    labels = [lbl for lbl in ordered_labels if lbl in present] + sorted(
        present - set(ordered_labels)
    )
    return [
        summarize_subgroup(df[df[column] == lbl], lbl, thresholds) for lbl in labels
    ]


def main() -> None:
    pred_df = pd.read_parquet(PROCESSED_DIR / "test_predictions.parquet")
    pred_df["age_band"] = pred_df["age_at_admission"].apply(assign_age_band)

    thresholds = [round(0.01 * i, 2) for i in range(1, 51)]

    fairness = {
        "min_deaths_for_reliable_judgement": MIN_DEATHS_RELIABLE,
        "axes": {
            "sex": {
                "title": "Sex",
                "rows": evaluate_axis(pred_df, "gender", ["F", "M", "Unknown"], thresholds),
            },
            "age_group": {
                "title": "Age group",
                "rows": evaluate_axis(
                    pred_df, "age_band", ["18–44", "45–64", "65–79", "80+"], thresholds
                ),
            },
            "ethnic_group": {
                "title": "Ethnic group (race held out of model inputs)",
                "rows": evaluate_axis(
                    pred_df,
                    "race_group",
                    ["White", "Black", "Hispanic/Latino", "Asian", "Other", "Unknown/Declined"],
                    thresholds,
                ),
            },
        },
    }

    eval_results = json.loads(EVAL_PATH.read_text(encoding="utf-8"))
    eval_results["fairness"] = fairness
    EVAL_PATH.write_text(json.dumps(eval_results, indent=2), encoding="utf-8")

    print("=== Step 3 Fairness Audit Summary (Unseen Test Patients, @5% cutoff) ===")
    for axis_key, axis_data in fairness["axes"].items():
        print(f"\n-- {axis_data['title']} --")
        for row in axis_data["rows"]:
            t05 = row["by_threshold"]["0.05"]
            flag = " [TOO SMALL <10 deaths]" if row["too_small_to_judge"] else ""
            auroc_str = f"{row['auroc']:.3f}" if row["auroc"] is not None else "N/A"
            rec_str = f"{100*t05['recall']:.1f}%" if t05["recall"] is not None else "N/A"
            far_str = (
                f"{100*t05['false_alarm_rate']:.1f}%"
                if t05["false_alarm_rate"] is not None
                else "N/A"
            )
            print(
                f"  {row['group']:<18} patients={row['n_patients']:>4}, "
                f"admissions={row['n_admissions']:>4}, deaths={row['n_deaths']:>2} "
                f"({100*row['death_rate']:.1f}%), pred={100*row['mean_predicted_risk']:.1f}%, "
                f"AUROC={auroc_str}, caught={t05['deaths_caught']}/{row['n_deaths']} ({rec_str}), "
                f"false_alarm_rate={far_str}{flag}"
            )


if __name__ == "__main__":
    main()
