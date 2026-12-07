"""Hospital Admission Mortality Risk Estimator — Classroom Research Dashboard.

Loads the pre-trained XGBoost model and pre-computed evaluation tables from disk
(never re-trains) and uses src.predict for strict admission-input validation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.predict import load_artifacts, predict_risk

st.set_page_config(
    page_title="Hospital Admission Mortality Risk Estimator",
    page_icon="🏥",
    layout="wide",
)

# Calm medical-research colour palette used consistently across cards and charts.
NAVY = "#1E4E79"
TEAL = "#2A7B88"
AMBER = "#C26D2D"
CORAL = "#B44332"
SLATE = "#64748B"
BORDER = "#DCE4EE"
CARD_BG = "#FFFFFF"

st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1180px;
    }}
    .header-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-left: 6px solid {NAVY};
        border-radius: 10px;
        padding: 1.25rem 1.5rem;
        margin-bottom: 1rem;
    }}
    .header-title {{
        margin: 0 0 0.35rem 0;
        font-size: 1.65rem;
        font-weight: 700;
        color: #13293D;
    }}
    .header-question {{
        margin: 0 0 0.75rem 0;
        font-size: 1.02rem;
        color: #334155;
    }}
    .tag-row {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
    }}
    .tag-pill {{
        display: inline-block;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        background: #EAF1F8;
        color: {NAVY};
        border: 1px solid #D0E0F0;
    }}
    .tag-warn {{
        background: #FDF2EE;
        color: {CORAL};
        border: 1px solid #F3CFC6;
    }}
    .kpi-card {{
        background: {CARD_BG};
        border: 1px solid {BORDER};
        border-radius: 10px;
        padding: 0.9rem 1rem;
        height: 100%;
    }}
    .kpi-label {{
        font-size: 0.80rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.03em;
        color: {SLATE};
        margin-bottom: 0.25rem;
    }}
    .kpi-value {{
        font-size: 1.55rem;
        font-weight: 700;
        color: #13293D;
        line-height: 1.2;
    }}
    .kpi-sub {{
        font-size: 0.84rem;
        color: #475569;
        margin-top: 0.3rem;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_and_meta():
    """Load the saved XGBoost pipeline and training metadata once per session."""
    return load_artifacts()


@st.cache_data
def get_reports() -> dict[str, pd.DataFrame]:
    """Load pre-computed evaluation and fairness CSVs saved by training/audit steps."""
    report_dir = Path("reports")
    return {
        "roc": pd.read_csv(report_dir / "roc_points.csv"),
        "calibration": pd.read_csv(report_dir / "calibration_points.csv"),
        "thresholds": pd.read_csv(report_dir / "threshold_metrics.csv"),
        "fairness": pd.read_csv(report_dir / "fairness_summary.csv"),
    }


def lookup_threshold_row(thresholds_df: pd.DataFrame, threshold_prob: float) -> pd.Series:
    """Return the pre-computed threshold row closest to the applied probability."""
    idx = (thresholds_df["threshold"] - threshold_prob).abs().idxmin()
    return thresholds_df.loc[idx]


def default_patient_form(metadata: dict) -> dict:
    """Provide a realistic starting admission example for classroom demonstrations."""
    cats = metadata["categories"]
    return {
        "age_at_admission": 68,
        "gender": "F" if "F" in cats["gender"] else cats["gender"][0],
        "admission_type": "EW EMER." if "EW EMER." in cats["admission_type"] else cats["admission_type"][0],
        "admission_location": (
            "EMERGENCY ROOM" if "EMERGENCY ROOM" in cats["admission_location"] else cats["admission_location"][0]
        ),
        "insurance": "Medicare" if "Medicare" in cats["insurance"] else cats["insurance"][0],
        "marital_status": "MARRIED" if "MARRIED" in cats["marital_status"] else cats["marital_status"][0],
        "language": "English" if "English" in cats["language"] else cats["language"][0],
        "came_from_ed": 1,
        "ed_hours": 5.0,
        "previous_admissions": 1,
    }


model, metadata = get_model_and_meta()
reports = get_reports()

thresholds_df = reports["thresholds"]
min_thr_pct = float(thresholds_df["threshold"].min() * 100.0)
max_thr_pct = float(thresholds_df["threshold"].max() * 100.0)
default_thr_pct = float(metadata.get("default_threshold", 0.05) * 100.0)

if "applied_threshold_pct" not in st.session_state:
    st.session_state["applied_threshold_pct"] = default_thr_pct

if "last_prediction" not in st.session_state:
    starter = default_patient_form(metadata)
    st.session_state["last_prediction"] = predict_risk(starter, model=model, metadata=metadata)

# --- Header card ---
st.markdown(
    """
    <div class="header-card">
      <div class="header-title">Hospital Admission Mortality Risk Estimator</div>
      <div class="header-question">
        <strong>Research question:</strong> Can we estimate, when a patient is admitted to hospital,
        their risk of dying during that admission using only 10 arrival facts?
      </div>
      <div class="tag-row">
        <span class="tag-pill">Synthetic MIMIC-style data</span>
        <span class="tag-pill">Admission-time inputs only</span>
        <span class="tag-pill">XGBoost (un-rebalanced probabilities)</span>
        <span class="tag-pill tag-warn">Not for clinical use</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# --- Alert-threshold control with Apply button ---
with st.form("threshold_form", border=True):
    ctrl_col1, ctrl_col2 = st.columns([4, 1], vertical_alignment="bottom")
    with ctrl_col1:
        pending_thr_pct = st.slider(
            "Alert threshold (% predicted mortality risk)",
            min_value=min_thr_pct,
            max_value=max_thr_pct,
            value=st.session_state["applied_threshold_pct"],
            step=0.5,
            format="%.1f%%",
            help="Admissions with predicted risk at or above this percentage trigger an alert.",
        )
    with ctrl_col2:
        apply_clicked = st.form_submit_button("Apply", type="primary", use_container_width=True)

if apply_clicked:
    st.session_state["applied_threshold_pct"] = float(pending_thr_pct)

applied_thr_pct = st.session_state["applied_threshold_pct"]
applied_thr_prob = applied_thr_pct / 100.0
thr_row = lookup_threshold_row(thresholds_df, applied_thr_prob)

xgb_m = metadata["models"]["xgboost"]
age_m = metadata["models"]["age_baseline"]
test_sum = metadata["test_summary"]

# --- Summary comparison cards ---
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">AUROC (95% CI)</div>
          <div class="kpi-value">{xgb_m['auroc']:.3f}</div>
          <div class="kpi-sub">
            CI {xgb_m['auroc_ci_low']:.3f}–{xgb_m['auroc_ci_high']:.3f}<br/>
            vs Age-only baseline: <strong>{age_m['auroc']:.3f}</strong> (+{xgb_m['auroc'] - age_m['auroc']:.3f})
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">AUPRC (Rare-event score)</div>
          <div class="kpi-value">{xgb_m['auprc']:.3f}</div>
          <div class="kpi-sub">
            vs No-skill baseline: <strong>{test_sum['no_skill_auprc']:.3f}</strong><br/>
            vs Age-only baseline: <strong>{age_m['auprc']:.3f}</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    deaths_caught = int(thr_row["deaths_caught"])
    deaths_missed = int(thr_row["deaths_missed"])
    total_deaths = deaths_caught + deaths_missed
    recall_pct = float(thr_row["recall"]) * 100.0
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">Deaths caught @ {applied_thr_pct:.1f}%</div>
          <div class="kpi-value">{deaths_caught} / {total_deaths}</div>
          <div class="kpi-sub">
            <strong>{recall_pct:.1f}%</strong> sensitivity ({deaths_missed} missed)<br/>
            vs "Ignore all" baseline: <strong>0 / {total_deaths}</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    false_alarms = int(thr_row["false_alarms"])
    flagged = int(thr_row["flagged"])
    precision_pct = float(thr_row["precision"]) * 100.0
    st.markdown(
        f"""
        <div class="kpi-card">
          <div class="kpi-label">False alarms @ {applied_thr_pct:.1f}%</div>
          <div class="kpi-value">{false_alarms:,}</div>
          <div class="kpi-sub">
            Out of <strong>{flagged:,}</strong> total alerts ({precision_pct:.1f}% true)<br/>
            Brier score: <strong>{xgb_m['brier']:.4f}</strong> (baseline {test_sum['no_skill_brier']:.4f})
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.write("")

# --- Dashboard Tabs ---
tab_perf, tab_predict, tab_fairness, tab_behind = st.tabs(
    ["Model performance", "Predict for one admission", "Fairness", "Behind the scenes"]
)

# ==================== TAB 1: MODEL PERFORMANCE ====================
with tab_perf:
    perf_left, perf_right = st.columns(2)

    with perf_left:
        # Confusion matrix built from pre-computed threshold counts.
        tn = int(thr_row["true_negatives"])
        fp = int(thr_row["false_alarms"])
        fn = int(thr_row["deaths_missed"])
        tp = int(thr_row["deaths_caught"])

        cm_z = [[tn, fp], [fn, tp]]
        cm_text = [
            [f"Cleared<br><b>{tn:,}</b>", f"False alarm<br><b>{fp:,}</b>"],
            [f"Missed death<br><b>{fn:,}</b>", f"Caught death<br><b>{tp:,}</b>"],
        ]
        fig_cm = go.Figure(
            data=go.Heatmap(
                z=cm_z,
                x=["Predicted: No alert", "Predicted: Alert"],
                y=["Actual: Survived", "Actual: Died"],
                text=cm_text,
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale=[[0, "#EEF4FA"], [1, NAVY]],
                showscale=False,
                hovertemplate="%{y} | %{x}: %{z:,} admissions<extra></extra>",
            )
        )
        fig_cm.update_layout(
            title=f"Confusion matrix at {applied_thr_pct:.1f}% alert threshold",
            height=350,
            margin=dict(l=20, r=20, t=50, b=20),
            yaxis=dict(autorange="reversed"),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig_cm, use_container_width=True)
        st.caption(
            f"At a {applied_thr_pct:.1f}% threshold, the model catches {tp} of {tp + fn} deaths "
            f"while raising {fp:,} false alarms among {tn + fp:,} surviving patients."
        )

    with perf_right:
        roc_df = reports["roc"]
        fig_roc = go.Figure()
        for model_name, color, dash in [
            ("XGBoost", NAVY, "solid"),
            ("Age-only baseline", AMBER, "dash"),
        ]:
            sub = roc_df[roc_df["model"] == model_name]
            fig_roc.add_trace(
                go.Scatter(
                    x=sub["fpr"],
                    y=sub["tpr"],
                    mode="lines",
                    name=model_name,
                    line=dict(color=color, width=2.5, dash=dash),
                )
            )
        # Diagonal random-guess line.
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                name="Coin flip (0.50)",
                line=dict(color=SLATE, width=1.5, dash="dot"),
            )
        )
        # Current threshold operating point on the ROC curve.
        op_fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        op_tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fig_roc.add_trace(
            go.Scatter(
                x=[op_fpr],
                y=[op_tpr],
                mode="markers",
                name=f"Applied threshold ({applied_thr_pct:.1f}%)",
                marker=dict(color=CORAL, size=11, line=dict(color="white", width=2)),
            )
        )
        fig_roc.update_layout(
            title="ROC curve (ranking deaths above survivors)",
            xaxis_title="False alarm rate",
            yaxis_title="Share of deaths caught (sensitivity)",
            height=380,
            margin=dict(l=20, r=20, t=50, b=90),
            legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="left", x=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_roc, use_container_width=True)
        st.caption(
            "Curves closer to the top-left corner separate higher-risk patients better; "
            "the red dot marks where your applied alert threshold sits."
        )

    cal_left, cal_right = st.columns(2)

    with cal_left:
        cal_df = reports["calibration"]
        fig_cal = go.Figure()
        max_axis_pct = (
            max(float(cal_df["mean_predicted"].max()), float(cal_df["observed_rate"].max()), 0.12) * 110.0
        )
        fig_cal.add_trace(
            go.Scatter(
                x=[0, max_axis_pct],
                y=[0, max_axis_pct],
                mode="lines",
                name="Perfect calibration",
                line=dict(color=SLATE, width=1.5, dash="dot"),
            )
        )
        for model_name, color in [("XGBoost", TEAL), ("Age-only baseline", AMBER)]:
            sub = cal_df[cal_df["model"] == model_name]
            fig_cal.add_trace(
                go.Scatter(
                    x=sub["mean_predicted"] * 100.0,
                    y=sub["observed_rate"] * 100.0,
                    mode="lines+markers",
                    name=model_name,
                    line=dict(color=color, width=2.5),
                    marker=dict(size=7),
                )
            )
        fig_cal.update_layout(
            title="Calibration check (predicted % vs observed %)",
            xaxis_title="Average predicted risk (%)",
            yaxis_title="Observed mortality (%)",
            height=370,
            margin=dict(l=20, r=20, t=50, b=85),
            legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="left", x=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_cal, use_container_width=True)
        st.caption(
            "Points sitting close to the dotted line mean a predicted 5% risk truly corresponds to about 5 deaths per 100 patients."
        )

    with cal_right:
        fig_thr = go.Figure()
        fig_thr.add_trace(
            go.Scatter(
                x=thresholds_df["threshold"] * 100.0,
                y=thresholds_df["deaths_caught"],
                mode="lines",
                name="Deaths caught",
                line=dict(color=NAVY, width=2.5),
            )
        )
        fig_thr.add_trace(
            go.Scatter(
                x=thresholds_df["threshold"] * 100.0,
                y=thresholds_df["false_alarms"],
                mode="lines",
                name="False alarms",
                line=dict(color=AMBER, width=2.5),
                yaxis="y2",
            )
        )
        fig_thr.add_vline(
            x=applied_thr_pct,
            line_dash="dash",
            line_color=CORAL,
            line_width=2,
        )
        fig_thr.update_layout(
            title="Alert threshold trade-off across cut-offs",
            xaxis_title="Alert threshold (%)",
            yaxis=dict(title="Deaths caught (of 52)"),
            yaxis2=dict(title="False alarms", overlaying="y", side="right"),
            height=370,
            margin=dict(l=20, r=20, t=50, b=85),
            legend=dict(orientation="h", yanchor="top", y=-0.26, xanchor="left", x=0),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_thr, use_container_width=True)
        st.caption(
            "Lowering the vertical dashed threshold catches more deaths (blue) at the cost of sharply more false alarms (amber)."
        )

# ==================== TAB 2: PREDICT FOR ONE ADMISSION ====================
with tab_predict:
    st.markdown(
        "Enter **only information available when the patient arrives**. "
        "Dropdowns show only categories the model learned from during training."
    )

    cats = metadata["categories"]
    starter = default_patient_form(metadata)
    prev_inputs = st.session_state["last_prediction"]["validated_input"]

    with st.form("single_admission_form", border=True):
        f1, f2 = st.columns(2)
        with f1:
            age_val = st.slider(
                "Age at admission (years)",
                min_value=18,
                max_value=110,
                value=int(prev_inputs.get("age_at_admission", starter["age_at_admission"])),
            )
            gender_val = st.selectbox(
                "Sex",
                options=cats["gender"],
                index=cats["gender"].index(prev_inputs.get("gender", starter["gender"])),
            )
            adm_type_val = st.selectbox(
                "Admission type",
                options=cats["admission_type"],
                index=cats["admission_type"].index(prev_inputs.get("admission_type", starter["admission_type"])),
            )
            adm_loc_val = st.selectbox(
                "Admitted from",
                options=cats["admission_location"],
                index=cats["admission_location"].index(
                    prev_inputs.get("admission_location", starter["admission_location"])
                ),
            )
            insurance_val = st.selectbox(
                "Insurance",
                options=cats["insurance"],
                index=cats["insurance"].index(prev_inputs.get("insurance", starter["insurance"])),
            )
        with f2:
            marital_val = st.selectbox(
                "Marital status",
                options=cats["marital_status"],
                index=cats["marital_status"].index(prev_inputs.get("marital_status", starter["marital_status"])),
            )
            lang_val = st.selectbox(
                "Language",
                options=cats["language"],
                index=cats["language"].index(prev_inputs.get("language", starter["language"])),
            )
            came_ed_choice = st.selectbox(
                "Came through Emergency Department?",
                options=["Yes", "No"],
                index=0 if int(prev_inputs.get("came_from_ed", 1)) == 1 else 1,
            )
            ed_hours_val = st.slider(
                "Hours spent in Emergency Department before admission",
                min_value=0.0,
                max_value=72.0,
                value=float(prev_inputs.get("ed_hours", starter["ed_hours"])),
                step=0.5,
            )
            prev_adm_val = st.slider(
                "Number of previous admissions",
                min_value=0,
                max_value=50,
                value=int(prev_inputs.get("previous_admissions", starter["previous_admissions"])),
            )

        predict_clicked = st.form_submit_button("Predict mortality risk", type="primary")

    if predict_clicked:
        came_ed_int = 1 if came_ed_choice == "Yes" else 0
        raw_record = {
            "age_at_admission": age_val,
            "gender": gender_val,
            "admission_type": adm_type_val,
            "admission_location": adm_loc_val,
            "insurance": insurance_val,
            "marital_status": marital_val,
            "language": lang_val,
            "came_from_ed": came_ed_int,
            "ed_hours": 0.0 if came_ed_int == 0 else ed_hours_val,
            "previous_admissions": prev_adm_val,
        }
        try:
            st.session_state["last_prediction"] = predict_risk(raw_record, model=model, metadata=metadata)
        except ValueError as err:
            st.error(f"Input rejected: {err}")

    pred = st.session_state["last_prediction"]
    risk_pct = float(pred["risk_percent"])
    avg_pct = float(test_sum["mortality_rate"] * 100.0)
    alert_triggered = risk_pct >= applied_thr_pct

    res_left, res_right = st.columns([1, 1.5])
    with res_left:
        st.metric("Estimated mortality risk", f"{risk_pct:.2f}%", delta=f"{risk_pct - avg_pct:+.2f}% vs 2.3% average")
        if alert_triggered:
            st.warning(
                f"Alert triggered: **{risk_pct:.2f}%** is at or above your applied **{applied_thr_pct:.1f}%** cut-off."
            )
        else:
            st.success(
                f"No alert: **{risk_pct:.2f}%** is below your applied **{applied_thr_pct:.1f}%** cut-off."
            )
    with res_right:
        fig_gauge = go.Figure(
            go.Bar(
                x=[avg_pct, risk_pct],
                y=["Dataset average", "This admission"],
                orientation="h",
                marker_color=[SLATE, CORAL if alert_triggered else TEAL],
                text=[f"{avg_pct:.1f}%", f"{risk_pct:.2f}%"],
                textposition="outside",
            )
        )
        fig_gauge.add_vline(x=applied_thr_pct, line_dash="dash", line_color=NAVY, line_width=2)
        fig_gauge.update_layout(
            title="Predicted risk compared with dataset average & threshold",
            xaxis_title="Mortality risk (%)",
            xaxis=dict(range=[0, max(risk_pct * 1.35, applied_thr_pct * 1.25, 10)]),
            height=220,
            margin=dict(l=20, r=30, t=45, b=20),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_gauge, use_container_width=True)
        st.caption(
            "This bar compares the admission's estimated risk against the 2.3% dataset average and the dashed alert cut-off."
        )

# ==================== TAB 3: FAIRNESS ====================
with tab_fairness:
    fair_df = reports["fairness"].copy()
    st.markdown(
        "Audited on the **1,000 unseen test patients (2,289 stays)** at the default **5.0%** threshold. "
        "Ethnicity (`race`) was **excluded from model inputs** and used only here."
    )

    dim_choice = st.radio(
        "View subgroup breakdown by:",
        options=["Sex", "Age group", "Ethnic group"],
        horizontal=True,
    )
    dim_sub = fair_df[fair_df["dimension"] == dim_choice].copy()
    dim_sub["bar_color"] = np.where(dim_sub["too_small_to_judge"], "#B0BEC5", NAVY)

    fig_fair = go.Figure(
        data=go.Bar(
            x=dim_sub["group"],
            y=dim_sub["auroc"],
            marker_color=dim_sub["bar_color"],
            text=[
                f"{a:.3f}" + (" *" if small else "")
                for a, small in zip(dim_sub["auroc"], dim_sub["too_small_to_judge"])
            ],
            textposition="outside",
            customdata=np.stack(
                [dim_sub["n_patients"], dim_sub["n_deaths"], dim_sub["judgment_note"]], axis=-1
            ),
            hovertemplate=(
                "%{x}<br>AUROC: %{y:.3f}<br>Patients: %{customdata[0]}<br>"
                "Deaths: %{customdata[1]}<br>%{customdata[2]}<extra></extra>"
            ),
        )
    )
    fig_fair.update_layout(
        title=f"AUROC by {dim_choice} (* grey bars have < 10 deaths)",
        yaxis=dict(title="AUROC", range=[0, 1.12]),
        height=340,
        margin=dict(l=20, r=20, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig_fair, use_container_width=True)
    st.caption(
        "Blue bars have at least 10 deaths; grey bars marked with * have fewer than 10 deaths and are too small to judge reliably."
    )

    display_cols = {
        "dimension": "Category",
        "group": "Group",
        "n_patients": "Patients",
        "n_admissions": "Admissions",
        "n_deaths": "Deaths",
        "auroc": "AUROC",
        "deaths_caught": "Deaths caught",
        "false_alarms": "False alarms",
        "judgment_note": "Sample check",
    }
    st.dataframe(
        fair_df[list(display_cols.keys())].rename(columns=display_cols),
        use_container_width=True,
        hide_index=True,
    )

# ==================== TAB 4: BEHIND THE SCENES ====================
with tab_behind:
    pred = st.session_state["last_prediction"]
    st.markdown(
        "Everything below shows **what the app actually sent into the saved XGBoost model** for the "
        "admission currently loaded in *Predict for one admission*, and what came back."
    )

    b_left, b_right = st.columns(2)
    with b_left:
        st.subheader("Exact 10 inputs sent to the model")
        st.json(pred["validated_input"])
    with b_right:
        st.subheader("Exact output returned")
        st.json(
            {
                "risk_probability": round(pred["risk_probability"], 6),
                "risk_percent": pred["risk_percent"],
                "applied_threshold_percent": applied_thr_pct,
                "alert_triggered": pred["risk_percent"] >= applied_thr_pct,
            }
        )

    # Extract grouped feature importances from the loaded XGBoost pipeline (no retraining).
    prep = model.named_steps["prep"]
    clf = model.named_steps["clf"]
    feature_names = prep.get_feature_names_out()
    importances = clf.feature_importances_

    grouped_imp: dict[str, float] = {}
    for fname, imp in zip(feature_names, importances):
        clean_name = fname.split("__", 1)[-1]
        # Sum one-hot encoded levels back to each of the 10 original inputs.
        matched = next((col for col in metadata["feature_columns"] if clean_name.startswith(col)), clean_name)
        grouped_imp[matched] = grouped_imp.get(matched, 0.0) + float(imp)

    imp_df = (
        pd.DataFrame({"input_feature": list(grouped_imp.keys()), "importance": list(grouped_imp.values())})
        .sort_values("importance", ascending=True)
    )
    fig_imp = go.Figure(
        go.Bar(
            x=imp_df["importance"] * 100.0,
            y=imp_df["input_feature"],
            orientation="h",
            marker_color=TEAL,
            text=[f"{v * 100:.1f}%" for v in imp_df["importance"]],
            textposition="outside",
        )
    )
    fig_imp.update_layout(
        title="Which of the 10 inputs XGBoost splits on most often",
        xaxis_title="Share of tree splits (%)",
        xaxis=dict(range=[0, max(imp_df["importance"] * 100.0) * 1.2]),
        height=360,
        margin=dict(l=20, r=30, t=50, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#FFFFFF",
    )
    st.plotly_chart(fig_imp, use_container_width=True)
    st.caption(
        "Higher bars show inputs the decision trees relied on more frequently; importance shows split frequency, not whether an input raises or lowers risk."
    )
