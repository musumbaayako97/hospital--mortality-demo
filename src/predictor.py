"""Input validation and single-admission risk prediction helpers.

Kept separate from the Streamlit UI so both the dashboard and automated
pytest tests run the exact same bounds checks, category checks, and model calls.
"""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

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

NUMERIC_COLUMNS = ["age_at_admission", "ed_hours", "prev_admissions_count"]

CATEGORICAL_COLUMNS = [
    "gender",
    "admission_type",
    "admission_location",
    "insurance",
    "marital_status",
    "language",
    "arrived_via_ed",
]

DEFAULT_NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "age_at_admission": (18.0, 120.0),
    "ed_hours": (0.0, 240.0),
    "prev_admissions_count": (0.0, 200.0),
}


def validate_input(
    record: dict[str, Any],
    allowed_categories: dict[str, list[str]],
    numeric_bounds: dict[str, tuple[float, float]] | None = None,
) -> dict[str, Any]:
    """Validate one admission record against training categories and sensible bounds.

    Raises ValueError with a plain-English message if any field is missing,
    out of range, or contains a category the model never saw in training.
    """
    bounds = numeric_bounds or DEFAULT_NUMERIC_BOUNDS

    missing_keys = [col for col in FEATURE_COLUMNS if col not in record]
    if missing_keys:
        raise ValueError(f"Missing required input(s): {', '.join(missing_keys)}")

    cleaned: dict[str, Any] = {}

    for col in NUMERIC_COLUMNS:
        raw_val = record[col]
        if isinstance(raw_val, bool) or raw_val is None:
            raise ValueError(f"'{col}' must be a valid number, got {raw_val!r}.")
        try:
            num_val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"'{col}' must be a valid number, got {raw_val!r}.") from exc

        if not math.isfinite(num_val):
            raise ValueError(f"'{col}' must be a finite number, got {raw_val!r}.")

        low, high = bounds[col]
        if num_val < low or num_val > high:
            raise ValueError(
                f"'{col}' value {num_val:g} is outside the allowed range ({low:g} to {high:g})."
            )
        cleaned[col] = int(num_val) if col == "prev_admissions_count" else float(num_val)

    for col in CATEGORICAL_COLUMNS:
        raw_val = record[col]
        if not isinstance(raw_val, str):
            raise ValueError(f"'{col}' must be text matching a known category, got {raw_val!r}.")
        val = raw_val.strip()
        valid_options = allowed_categories.get(col, [])
        if val not in valid_options:
            raise ValueError(
                f"'{col}' value '{val}' was not seen during model training."
            )
        cleaned[col] = val

    return cleaned


def predict_single(record: dict[str, Any], bundle: dict[str, Any]) -> dict[str, Any]:
    """Validate inputs and compute un-rebalanced mortality probabilities."""
    cleaned = validate_input(
        record=record,
        allowed_categories=bundle["allowed_categories"],
        numeric_bounds=bundle.get("numeric_bounds", DEFAULT_NUMERIC_BOUNDS),
    )

    row_df = pd.DataFrame([cleaned], columns=FEATURE_COLUMNS)
    xgb_prob = float(bundle["xgb_pipeline"].predict_proba(row_df)[0, 1])
    baseline_prob = float(bundle["baseline_pipeline"].predict_proba(row_df)[0, 1])

    return {
        "validated_inputs": cleaned,
        "xgb_probability": xgb_prob,
        "baseline_probability": baseline_prob,
    }
