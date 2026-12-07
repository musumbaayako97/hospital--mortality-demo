"""Prepare leak-free, admission-time hospital data and patient-grouped splits.

Reads only the top-level CSV files in ``data/data set 3/`` (without modifying
them), engineers the 10 inputs available at hospital admission, holds out
``race_group`` strictly for fairness auditing, verifies expected counts, and
saves 80/20 patient-grouped train/test splits to ``processed/``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA_DIR = Path("data/data set 3")
PROCESSED_DIR = Path("processed")

# Exactly the 10 inputs available at hospital admission (race is held out for fairness).
FEATURE_COLUMNS = [
    "age_at_admission",
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "marital_status",
    "language",
    "arrived_via_ed",
    "ed_hours",
    "prev_admissions_count",
]

CATEGORICAL_COLUMNS = [
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "marital_status",
    "language",
    "arrived_via_ed",
]

TARGET_COLUMN = "hospital_expire_flag"
AUDIT_COLUMNS = ["subject_id", "race_group"]

# Columns intentionally excluded to avoid future-outcome leakage or overfitting to IDs.
EXCLUDED_COLUMNS = {
    "Unnamed: 0",
    "hadm_id",
    "deathtime",
    "discharge_location",
    "dischtime",
    "dod",
    "edouttime",
    "admit_provider_id",
    "race",
    "anchor_age",
    "anchor_year",
    "anchor_year_group",
    "admittime",
    "edregtime",
    "icd_code",
    "icd_version",
    "seq_num",
}


def map_race_group(raw_race: object) -> str:
    """Group 33 fine-grained race labels into 6 standard reporting categories."""
    if pd.isna(raw_race):
        return "Unknown/Declined"
    label = str(raw_race).strip().upper()
    if label in {"UNKNOWN", "UNABLE TO OBTAIN", "PATIENT DECLINED TO ANSWER", ""}:
        return "Unknown/Declined"
    if label.startswith("WHITE"):
        return "White"
    if label.startswith("BLACK"):
        return "Black"
    if label.startswith("HISPANIC") or label == "SOUTH AMERICAN":
        return "Hispanic/Latino"
    if label.startswith("ASIAN"):
        return "Asian"
    return "Other"


def load_raw_tables(data_dir: Path = DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load patients and admissions CSVs directly from the top of the data folder."""
    patients_path = data_dir / "patients_table.csv"
    admissions_path = data_dir / "patient_admissions.csv"

    # Read only the specific CSV filenames so hidden folders like .ipynb_checkpoints are ignored.
    patients = pd.read_csv(patients_path)
    admissions = pd.read_csv(admissions_path)

    # Drop the unnamed spreadsheet row-index column if present.
    patients = patients.drop(
        columns=[c for c in patients.columns if c.startswith("Unnamed:") or c == ""]
    )
    admissions = admissions.drop(
        columns=[c for c in admissions.columns if c.startswith("Unnamed:") or c == ""]
    )

    return patients, admissions


def build_admission_features(
    patients: pd.DataFrame, admissions: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join tables and derive the 10 admission-time features without future leakage."""
    df = admissions.merge(
        patients[["subject_id", "gender", "anchor_age", "anchor_year"]],
        on="subject_id",
        how="left",
        validate="many_to_one",
    )

    admit_dt = pd.to_datetime(df["admittime"], errors="raise")
    edreg_dt = pd.to_datetime(df["edregtime"], errors="coerce")

    # Derive age at each specific admission rather than keeping raw de-identified anchor fields.
    df["age_at_admission"] = (df["anchor_age"] + (admit_dt.dt.year - df["anchor_year"])).astype(float)

    # Derive ED arrival flag and pre-admission ED duration in hours.
    df["arrived_via_ed"] = np.where(edreg_dt.notna(), "Yes", "No")
    raw_ed_hours = (admit_dt - edreg_dt).dt.total_seconds() / 3600.0
    negative_ed_count = int((raw_ed_hours < 0).sum())
    df["ed_hours"] = raw_ed_hours.fillna(0.0).clip(lower=0.0).round(2)

    # Sort chronologically per patient so previous admissions count looks strictly backward in time.
    df["_admit_dt"] = admit_dt
    df = df.sort_values(["subject_id", "_admit_dt", "hadm_id"]).reset_index(drop=True)
    df["prev_admissions_count"] = df.groupby("subject_id").cumcount().astype(int)

    # Keep missing categorical values explicit as "Unknown" rather than dropping patients.
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].fillna("Unknown").astype(str).str.strip()
        df.loc[df[col] == "", col] = "Unknown"

    # Group race strictly for fairness auditing; never included in FEATURE_COLUMNS.
    df["race_group"] = df["race"].apply(map_race_group)
    df[TARGET_COLUMN] = df[TARGET_COLUMN].astype(int)

    # Retain only model features, target, and audit identifiers.
    keep_cols = FEATURE_COLUMNS + [TARGET_COLUMN] + AUDIT_COLUMNS
    prepared = df[keep_cols].copy()

    diagnostics = {"clipped_negative_ed_hours": negative_ed_count}
    return prepared, diagnostics


def split_by_patient(
    df: pd.DataFrame, n_splits: int = 5, random_state: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split 80% train / 20% test grouped by patient so no person appears on both sides."""
    splitter = StratifiedGroupKFold(
        n_splits=n_splits, shuffle=True, random_state=random_state
    )
    train_idx, test_idx = next(
        splitter.split(df[FEATURE_COLUMNS], df[TARGET_COLUMN], groups=df["subject_id"])
    )
    train_df = df.iloc[train_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].reset_index(drop=True)

    # Automatic leakage check: confirm zero shared patients between splits.
    overlap = set(train_df["subject_id"]).intersection(set(test_df["subject_id"]))
    assert len(overlap) == 0, f"Patient leakage detected: {len(overlap)} shared subject_ids!"
    return train_df, test_df


def main() -> None:
    patients, admissions = load_raw_tables()
    prepared, diagnostics = build_admission_features(patients, admissions)

    # Automatic dataset integrity checks from our plan.
    n_patients = prepared["subject_id"].nunique()
    n_admissions = len(prepared)
    n_deaths = int(prepared[TARGET_COLUMN].sum())
    death_rate_pct = 100.0 * n_deaths / n_admissions

    assert n_patients == 5000, f"Expected 5,000 patients, got {n_patients}"
    assert n_admissions == 11828, f"Expected 11,828 admissions, got {n_admissions}"
    assert n_deaths == 274, f"Expected 274 deaths, got {n_deaths}"
    assert not any(col in FEATURE_COLUMNS for col in EXCLUDED_COLUMNS), "Excluded column found in features!"
    assert "race" not in FEATURE_COLUMNS and "race_group" not in FEATURE_COLUMNS

    train_df, test_df = split_by_patient(prepared)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(PROCESSED_DIR / "train.parquet", index=False)
    test_df.to_parquet(PROCESSED_DIR / "test.parquet", index=False)

    summary = {
        "total_patients": n_patients,
        "total_admissions": n_admissions,
        "total_deaths": n_deaths,
        "death_rate_pct": round(death_rate_pct, 2),
        "train_patients": int(train_df["subject_id"].nunique()),
        "train_admissions": len(train_df),
        "train_deaths": int(train_df[TARGET_COLUMN].sum()),
        "test_patients": int(test_df["subject_id"].nunique()),
        "test_admissions": len(test_df),
        "test_deaths": int(test_df[TARGET_COLUMN].sum()),
        "patient_overlap": 0,
        "age_min": float(prepared["age_at_admission"].min()),
        "age_max": float(prepared["age_at_admission"].max()),
        "ed_hours_max": float(prepared["ed_hours"].max()),
        "prev_admissions_max": int(prepared["prev_admissions_count"].max()),
        **diagnostics,
    }
    (PROCESSED_DIR / "prep_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
