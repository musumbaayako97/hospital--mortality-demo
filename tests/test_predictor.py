"""Unit tests for input validation and single-admission risk prediction."""

from __future__ import annotations

import joblib
import pytest

from src.predictor import predict_single, validate_input


@pytest.fixture(scope="module")
def bundle():
    return joblib.load("artifacts/model_bundle.joblib")


def make_valid_record(bundle) -> dict:
    return dict(bundle["default_values"])


def test_valid_prediction_returns_probabilities(bundle) -> None:
    record = make_valid_record(bundle)
    result = predict_single(record, bundle)
    assert 0.0 <= result["xgb_probability"] <= 1.0
    assert 0.0 <= result["baseline_probability"] <= 1.0
    assert result["validated_inputs"]["age_at_admission"] == float(record["age_at_admission"])


@pytest.mark.parametrize("bad_age", [150, -5, 10, float("nan")])
def test_rejects_impossible_age(bundle, bad_age) -> None:
    record = make_valid_record(bundle)
    record["age_at_admission"] = bad_age
    with pytest.raises(ValueError, match="age_at_admission"):
        validate_input(record, bundle["allowed_categories"], bundle["numeric_bounds"])


def test_rejects_negative_ed_hours_and_prev_admissions(bundle) -> None:
    record = make_valid_record(bundle)
    record["ed_hours"] = -1.0
    with pytest.raises(ValueError, match="ed_hours"):
        validate_input(record, bundle["allowed_categories"], bundle["numeric_bounds"])

    record = make_valid_record(bundle)
    record["prev_admissions_count"] = -2
    with pytest.raises(ValueError, match="prev_admissions_count"):
        validate_input(record, bundle["allowed_categories"], bundle["numeric_bounds"])


def test_rejects_unseen_category(bundle) -> None:
    record = make_valid_record(bundle)
    record["insurance"] = "MartianHealthPlan"
    with pytest.raises(ValueError, match="not seen during model training"):
        validate_input(record, bundle["allowed_categories"], bundle["numeric_bounds"])


def test_rejects_missing_field(bundle) -> None:
    record = make_valid_record(bundle)
    del record["language"]
    with pytest.raises(ValueError, match="Missing required input"):
        validate_input(record, bundle["allowed_categories"], bundle["numeric_bounds"])
