# Hospital Admission Mortality Risk Estimator

Classroom research dashboard built step by step with healthcare professionals to demonstrate how an admission-time machine learning model (**XGBoost**) works, how rare-event trade-offs behave, and why fairness checks need sufficient sample sizes.

> **Disclaimer:** Trained on synthetic MIMIC-style data. For educational demonstration only — **not for clinical use**.

## What is included online
- `app.py` — Streamlit research dashboard (loads saved model and pre-computed charts; never re-trains)
- `src/predict.py` — Input validation and single-admission prediction helper
- `tests/test_predict.py` — Automated `pytest` checks for invalid inputs and unseen categories
- `models/` — Saved `mortality_xgb.joblib` pipeline and `model_metadata.json`
- `reports/` — Pre-computed `roc_points.csv`, `calibration_points.csv`, `threshold_metrics.csv`, and `fairness_summary.csv`
- `.streamlit/config.toml` — Calm clinical-research colour theme
- `requirements.txt` — Pinned Python 3.12 dependencies

Raw and processed patient datasets (`data/`) and the local virtual environment (`.venv/`) are excluded via `.gitignore` and are never uploaded.

## Exact Streamlit Community Cloud settings
- **Repository:** `<your-github-username>/<your-repo-name>`
- **Branch:** `main`
- **Main file path:** `app.py`
- **Python version** (*Advanced settings*): `3.12`
