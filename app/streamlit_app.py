"""Stroke risk CDSS prototype (Streamlit).

Run from the project folder:
    streamlit run app/streamlit_app.py

The app loads the Logistic Regression pipeline, SHAP background matrix and
frozen threshold exported by the group's notebook. It never stores data
outside the browser session.
"""

import io
import os
import sys
from datetime import datetime

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cdss_core as core  # noqa: E402

ARTIFACT_DIR = os.environ.get(
    "STROKE_CDSS_ARTIFACTS",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "artifacts"),
)

st.set_page_config(page_title="Stroke Risk CDSS Prototype", page_icon="🩺", layout="wide")


@st.cache_resource
def get_artifacts(folder):
    return core.load_artifacts(folder)


try:
    ART = get_artifacts(ARTIFACT_DIR)
except FileNotFoundError as e:
    st.error(str(e))
    st.info(
        "Copy optimal_stroke_pipeline.pkl, shap_background_lr.pkl and cdss_config.json "
        "from the notebook's artifacts folder into the artifacts folder, or run "
        "python scripts/train_lr.py."
    )
    st.stop()

CFG = ART.config
TAU = float(CFG["frozen_threshold_tau"])
M = CFG.get("holdout_metrics", {})
CONF = CFG.get("holdout_confusion")

# ---------------------------------------------------------------- examples
EXAMPLES = {
    "Dataset record 9046 (stroke = 1)": dict(
        gender="Male", age=67.0, hypertension=0, heart_disease=1, ever_married="Yes",
        work_type="Private", Residence_type="Urban", avg_glucose_level=228.69,
        bmi=36.6, smoking_status="formerly smoked",
    ),
    "Dataset record 51676, BMI missing (stroke = 1)": dict(
        gender="Female", age=61.0, hypertension=0, heart_disease=0, ever_married="Yes",
        work_type="Self-employed", Residence_type="Rural", avg_glucose_level=202.21,
        bmi=None, smoking_status="never smoked",
    ),
    "Dataset record 60148 (stroke = 0)": dict(
        gender="Male", age=34.0, hypertension=0, heart_disease=0, ever_married="Yes",
        work_type="Private", Residence_type="Urban", avg_glucose_level=80.81,
        bmi=33.2, smoking_status="never smoked",
    ),
}

WORK = ["Private", "Self-employed", "Govt_job", "children", "Never_worked"]
WORK_LABEL = {
    "Private": "Private sector",
    "Self-employed": "Self-employed",
    "Govt_job": "Government job",
    "children": "Child (not working age)",
    "Never_worked": "Never worked",
}
SMOKE = ["never smoked", "formerly smoked", "smokes", "Unknown"]
SMOKE_LABEL = core.SMOKING_DISPLAY

DEFAULTS = dict(
    gender="Female", age=55.0, hypertension=0, heart_disease=0, ever_married="Yes",
    work_type="Private", Residence_type="Urban", avg_glucose_level=100.0,
    bmi=27.0, smoking_status="never smoked",
)


def set_form(values):
    for k, v in values.items():
        if k == "bmi":
            st.session_state["bmi_missing"] = v is None
            st.session_state["bmi"] = 27.0 if v is None else float(v)
        elif k in ("hypertension", "heart_disease"):
            st.session_state[k] = "Yes" if v == 1 else "No"
        elif k == "age":
            # Age is entered in whole years.
            st.session_state["age"] = int(round(v))
        else:
            st.session_state[k] = v


if "init" not in st.session_state:
    set_form(DEFAULTS)
    st.session_state["init"] = True
    st.session_state["log"] = []
    st.session_state["result"] = None

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown("### Stroke Risk CDSS")
    st.caption("Research prototype · Logistic Regression")
    st.metric("Frozen threshold (τ*)", f"{TAU:.2f}")
    if M:
        c1, c2 = st.columns(2)
        c1.metric("Recall", f"{M['recall_sensitivity']*100:.0f}%")
        c2.metric("Precision", f"{M['precision']*100:.0f}%")
        c1.metric("Specificity", f"{M['specificity']*100:.0f}%")
        c2.metric("ROC-AUC", f"{M['roc_auc']:.3f}")
        st.caption("Hold-out test set results (20% of the data, used once).")
    st.divider()
    st.markdown("**Load an example**")
    for name, vals in EXAMPLES.items():
        if st.button(name, width="stretch"):
            set_form(vals)
            st.session_state["result"] = None
    if st.button("Clear form", width="stretch"):
        set_form(DEFAULTS)
        st.session_state["result"] = None
    st.divider()
    st.caption(
        "Not a medical device. It flags patients who resemble people with a recorded "
        "stroke in the training data, so a clinician can decide on follow-up. "
        "It does not diagnose stroke or predict future strokes."
    )

for w in core.version_warnings(CFG):
    st.warning(w)

st.title("Stroke risk screening aid")
st.caption(
    "Enter the patient's details. The model returns a cost-weighted risk score, compares "
    "it with the frozen threshold, and explains which details pushed the score up or down."
)

tab_screen, tab_log, tab_about = st.tabs(["Screen a patient", "Session log", "About this model"])

# ---------------------------------------------------------------- screen
with tab_screen:
    left, right = st.columns([1, 1.25], gap="large")

    with left:
        st.subheader("Patient details")
        # Outside the form so ticking it greys out the BMI box straight away.
        st.checkbox(
            "BMI not measured (the model estimates it from similar patients)",
            key="bmi_missing",
        )
        with st.form("patient"):
            a, b = st.columns(2)
            a.number_input(
                "Age (years)", min_value=0, max_value=110, step=1, format="%d", key="age"
            )
            b.selectbox("Sex", ["Female", "Male"], key="gender")
            a.selectbox("Hypertension diagnosis", ["No", "Yes"], key="hypertension")
            b.selectbox("Heart disease diagnosis", ["No", "Yes"], key="heart_disease")
            a.selectbox("Ever married", ["Yes", "No"], key="ever_married")
            b.selectbox("Residence", ["Urban", "Rural"], key="Residence_type")
            a.selectbox("Work type", WORK, format_func=WORK_LABEL.get, key="work_type")
            b.selectbox("Smoking status", SMOKE, format_func=SMOKE_LABEL.get, key="smoking_status")
            st.markdown("**Measurements**")
            a, b = st.columns(2)
            a.number_input(
                "Average blood glucose level (mg/dL)", min_value=40.0, max_value=400.0, step=0.5,
                key="avg_glucose_level",
            )
            b.number_input(
                "BMI (kg/m²)", min_value=10.0, max_value=100.0, step=0.1, key="bmi",
                disabled=st.session_state.get("bmi_missing", False),
                help="Leave blank by ticking 'BMI not measured' above.",
            )
            submitted = st.form_submit_button("Check risk", type="primary", width="stretch")

    if submitted:
        s = st.session_state
        patient = dict(
            gender=s.gender,
            age=float(s.age),
            hypertension=1 if s.hypertension == "Yes" else 0,
            heart_disease=1 if s.heart_disease == "Yes" else 0,
            ever_married=s.ever_married,
            work_type=s.work_type,
            Residence_type=s.Residence_type,
            avg_glucose_level=float(s.avg_glucose_level),
            bmi=None if s.bmi_missing else float(s.bmi),
            smoking_status=s.smoking_status,
        )
        res = core.score_patient(ART, patient)
        s["result"] = (patient, res)
        s["log"].append(
            {
                "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                **{k: (np.nan if v is None else v) for k, v in patient.items()},
                "smoking_status": core.SMOKING_DISPLAY.get(patient["smoking_status"]),
                "risk_score": round(res.score, 4),
                "threshold": TAU,
                "flag": "Flag for follow-up" if res.flagged else "No flag",
            }
        )

    with right:
        if st.session_state["result"] is None:
            st.info("Fill in the form and press **Check risk**.")
        else:
            patient, res = st.session_state["result"]
            for w in res.warnings:
                st.warning(w)
            if res.flagged:
                st.error(
                    f"### Flag for follow-up\nRisk score **{res.score:.2f}** is at or above "
                    f"the threshold of **{TAU:.2f}**."
                )
            else:
                st.success(
                    f"### No flag\nRisk score **{res.score:.2f}** is below the threshold "
                    f"of **{TAU:.2f}**."
                )

            gauge = pd.DataFrame({"x": [0.0], "x2": [1.0]})
            base = alt.Chart(gauge).mark_bar(height=14, color="#e6e6e6").encode(
                x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1]), title="Cost-weighted risk score"),
                x2="x2:Q",
            )
            fill = alt.Chart(pd.DataFrame({"x": [0.0], "x2": [res.score]})).mark_bar(
                height=14, color="#d62728" if res.flagged else "#2c7fb8"
            ).encode(x="x:Q", x2="x2:Q")
            rule = alt.Chart(pd.DataFrame({"t": [TAU]})).mark_rule(
                color="black", strokeDash=[4, 3], size=2
            ).encode(x="t:Q")
            label = alt.Chart(pd.DataFrame({"t": [TAU], "y": [0]})).mark_text(
                text=f"τ* = {TAU:.2f}", dy=-16, fontSize=12
            ).encode(x="t:Q")
            st.altair_chart((base + fill + rule + label).properties(height=60), width="stretch")

            if CONF:
                flagged_total = CONF["TP"] + CONF["FP"]
                st.caption(
                    f"How to read this: on the hold-out test set, {CONF['TP']} of the "
                    f"{flagged_total} flagged patients ({CONF['TP']/flagged_total*100:.0f}%) "
                    f"had a recorded stroke, and {CONF['TP']} of {CONF['TP'] + CONF['FN']} "
                    f"stroke patients ({M['recall_sensitivity']*100:.0f}%) were flagged. "
                    "The score is not a probability, because the model was trained with "
                    "balanced class weights."
                )
            else:
                st.caption(
                    "The score is not a probability, because the model was trained with "
                    "balanced class weights. Compare it only with the threshold."
                )

            st.subheader("Why this result")
            c = res.contributions.copy()
            c["bar_label"] = c["label"] + " = " + c["value"]
            chart = (
                alt.Chart(c)
                .mark_bar(size=22)
                .encode(
                    x=alt.X("shap:Q", title="Contribution to log-odds (SHAP)"),
                    y=alt.Y("bar_label:N", sort=None, title=None,
                            axis=alt.Axis(labelLimit=320, labelOverlap=False)),
                    color=alt.Color(
                        "direction:N",
                        scale=alt.Scale(domain=["Raises score", "Lowers score"],
                                        range=["#d62728", "#2c7fb8"]),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("label:N", title="Feature"),
                        alt.Tooltip("value:N", title="Patient value"),
                        alt.Tooltip("shap:Q", title="SHAP", format="+.3f"),
                    ],
                )
                .properties(height=alt.Step(32))
            )
            st.altair_chart(chart, width="stretch")

            ups = c[c.shap > 0].head(3)
            downs = c[c.shap < 0].head(2)
            parts = []
            if len(ups):
                parts.append("Raised most by " + ", ".join(
                    f"{r.label.lower()} ({r.value})" for r in ups.itertuples()) + ".")
            if len(downs):
                parts.append("Lowered most by " + ", ".join(
                    f"{r.label.lower()} ({r.value})" for r in downs.itertuples()) + ".")
            st.write(" ".join(parts))
            st.caption(
                f"Average patient log-odds {res.base_logit:+.2f} + sum of contributions "
                f"{c.shap.sum():+.2f} = this patient's log-odds {res.logit:+.2f}. "
                f"Computed in {res.latency_ms:.0f} ms."
            )

# ---------------------------------------------------------------- log
with tab_log:
    log = st.session_state["log"]
    if not log:
        st.info("No patients checked yet in this session.")
    else:
        df_log = pd.DataFrame(log).rename(
            columns={**core.LABELS, "time": "Time", "risk_score": "Risk score", "threshold": "Threshold", "flag": "Result"}
        )
        st.dataframe(df_log, width="stretch", hide_index=True)
        buf = io.StringIO()
        df_log.to_csv(buf, index=False)
        c1, c2 = st.columns([1, 1])
        c1.download_button("Download log (CSV)", buf.getvalue(), "cdss_session_log.csv",
                           "text/csv", width="stretch")
        if c2.button("Clear log", width="stretch"):
            st.session_state["log"] = []
            st.rerun()
    st.caption("The log lives only in this browser session. Nothing is saved to disk.")

# ---------------------------------------------------------------- about
with tab_about:
    st.subheader("Model")
    st.write(
        f"**{CFG.get('winning_model', 'Logistic Regression')}**, trained on the Kaggle "
        "Stroke Prediction Dataset with a stratified 80/20 split (random_state = 42), "
        "5-fold stratified cross-validation, and grid search on ROC-AUC. The threshold "
        f"τ* = {TAU:.2f} was chosen on out-of-fold training predictions to minimise "
        f"{CFG['clinical_cost_matrix']['C_FN']} × missed strokes + "
        f"{CFG['clinical_cost_matrix']['C_FP']} × false alarms."
    )
    hp = CFG.get("best_hyperparameters", {})
    if hp:
        st.write("Selected settings: " + ", ".join(f"`{k}` = {v}" for k, v in hp.items()))

    if M:
        st.subheader("Hold-out test results")
        mt = pd.DataFrame(
            [
                ("Recall (sensitivity)", f"{M['recall_sensitivity']:.4f}"),
                ("Specificity", f"{M['specificity']:.4f}"),
                ("Precision", f"{M['precision']:.4f}"),
                ("F2-score", f"{M['f2_score']:.4f}"),
                ("ROC-AUC", f"{M['roc_auc']:.4f}"),
                ("Brier score", f"{M['brier_score']:.4f}"),
                ("10:1 clinical cost", f"{M['clinical_cost_10_to_1']}"),
            ],
            columns=["Measure", "Value"],
        )
        st.dataframe(mt, hide_index=True, width="content")
    if CONF:
        st.write("Confusion matrix at τ*:")
        cm = pd.DataFrame(
            [[CONF["TN"], CONF["FP"]], [CONF["FN"], CONF["TP"]]],
            index=["Actual: no stroke", "Actual: stroke"],
            columns=["Predicted: no flag", "Predicted: flag"],
        )
        st.dataframe(cm, width="content")

    st.subheader("Limits")
    st.markdown(
        "- The label records whether a patient **has had** a stroke. The model flags people "
        "who resemble stroke patients; it does not forecast future strokes.\n"
        "- The dataset's original source is not disclosed (\"Confidential Source\"), and it "
        "is not a Filipino patient sample. The model has not been tested on local patients.\n"
        "- The score comes from a class-weighted model, so it is a relative score, not a "
        "probability.\n"
        "- A missing BMI is filled in from similar patients (KNN imputation).\n"
        "- This is a research prototype. It is not approved for clinical use."
    )

    st.subheader("Files and versions")
    vers = CFG.get("library_versions", {})
    st.write(", ".join(f"{k} {v}" for k, v in vers.items()) or "Not recorded")
    if CFG.get("dataset_sha256"):
        st.write(f"Dataset SHA-256: `{CFG['dataset_sha256']}`")
    st.write(f"Artifacts folder: `{os.path.abspath(ARTIFACT_DIR)}`")
