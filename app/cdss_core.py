"""Core logic for the stroke risk CDSS prototype (no Streamlit code here).

Loads the three artifacts exported by the notebook (or scripts/train_lr.py),
scores one patient, and explains the score with SHAP LinearExplainer.
Keeping this separate from the interface lets the tests check it directly.
"""

import json
import os
import time
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn

PIPELINE_FILE = "optimal_stroke_pipeline.pkl"
BACKGROUND_FILE = "shap_background_lr.pkl"
CONFIG_FILE = "cdss_config.json"

# The 10 raw inputs, in the order the notebook used for training.
INPUT_COLUMNS = [
    "gender",
    "age",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "avg_glucose_level",
    "bmi",
    "smoking_status",
]

PARENTS = [
    "age",
    "avg_glucose_level",
    "bmi",
    "gender",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]

LABELS = {
    "age": "Age",
    "avg_glucose_level": "Average blood glucose level",
    "bmi": "BMI",
    "gender": "Sex",
    "hypertension": "Hypertension",
    "heart_disease": "Heart disease",
    "ever_married": "Ever married",
    "work_type": "Work type",
    "Residence_type": "Residence",
    "smoking_status": "Smoking status",
}

# Wording for smoking status shown to users, as suggested by the validating
# physician. The model still receives the dataset's own values (the keys).
SMOKING_DISPLAY = {
    "never smoked": "Non-smoker",
    "formerly smoked": "Former smoker",
    "smokes": "Current smoker",
    "Unknown": "Unknown / not asked",
}

# Ranges seen in the training data (used only for warnings if the config
# exported by the notebook does not include them).
DEFAULT_RANGES = {"age": [0.08, 82.0], "avg_glucose_level": [55.12, 271.74], "bmi": [10.3, 97.6]}


@dataclass
class Artifacts:
    pipeline: object
    background: np.ndarray
    config: dict
    explainer: object
    feature_names: list


@dataclass
class Result:
    score: float          # cost-weighted relative risk score (predict_proba of the balanced model)
    threshold: float      # frozen tau*
    flagged: bool
    base_logit: float     # SHAP expected value (log-odds)
    logit: float          # model log-odds for this patient
    contributions: pd.DataFrame  # one row per parent feature
    warnings: list
    latency_ms: float


def load_artifacts(folder):
    paths = {n: os.path.join(folder, n) for n in (PIPELINE_FILE, BACKGROUND_FILE, CONFIG_FILE)}
    missing = [n for n, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(
            "Missing artifact file(s) in " + folder + ": " + ", ".join(missing)
        )
    pipeline = joblib.load(paths[PIPELINE_FILE])
    background = np.asarray(joblib.load(paths[BACKGROUND_FILE]))
    with open(paths[CONFIG_FILE]) as f:
        config = json.load(f)

    model = pipeline.named_steps["classifier"]
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.LinearExplainer(model, masker)
    names = [
        n.replace("num__", "").replace("cat__", "")
        for n in pipeline.named_steps["preprocessor"].get_feature_names_out()
    ]
    return Artifacts(pipeline, background, config, explainer, names)


def version_warnings(config):
    """Warn if the running scikit-learn differs from the one that saved the model."""
    saved = config.get("library_versions", {}).get("scikit_learn")
    if saved and saved != sklearn.__version__:
        return [
            f"The model was saved with scikit-learn {saved}, but this computer runs "
            f"{sklearn.__version__}. Install scikit-learn=={saved} to avoid errors "
            "or small differences in scores."
        ]
    return []


def parent_of(encoded):
    for p in PARENTS:
        if encoded == p or encoded.startswith(p + "_"):
            return p
    return encoded


def range_warnings(patient, config):
    ranges = config.get("training_ranges", DEFAULT_RANGES)
    out = []
    for col in ("age", "avg_glucose_level", "bmi"):
        v = patient.get(col)
        if v is None or (isinstance(v, float) and np.isnan(v)):
            continue
        lo, hi = ranges[col]
        if v < lo or v > hi:
            out.append(
                f"{LABELS[col]} = {v:g} is outside the training data range ({lo:g} to {hi:g}). "
                "The score is less reliable."
            )
    return out


def make_frame(patient):
    row = {c: patient.get(c) for c in INPUT_COLUMNS}
    if row["bmi"] is None:
        row["bmi"] = np.nan
    df = pd.DataFrame([row], columns=INPUT_COLUMNS)
    df["hypertension"] = df["hypertension"].astype(int)
    df["heart_disease"] = df["heart_disease"].astype(int)
    df["age"] = df["age"].astype(float)
    df["avg_glucose_level"] = df["avg_glucose_level"].astype(float)
    df["bmi"] = df["bmi"].astype(float)
    return df


def score_patient(art, patient):
    t0 = time.perf_counter()
    X = make_frame(patient)
    score = float(art.pipeline.predict_proba(X)[0, 1])
    tau = float(art.config["frozen_threshold_tau"])

    Xt = art.pipeline[:-1].transform(X)
    sv = np.asarray(art.explainer.shap_values(Xt))[0]
    base = float(np.ravel(art.explainer.expected_value)[0])
    logit = float(art.pipeline.named_steps["classifier"].decision_function(Xt)[0])
    latency = (time.perf_counter() - t0) * 1000

    enc = pd.DataFrame({"encoded": art.feature_names, "shap": sv})
    enc["feature"] = enc["encoded"].map(parent_of)
    contrib = enc.groupby("feature", sort=False)["shap"].sum().reset_index()
    contrib["label"] = contrib["feature"].map(LABELS)
    contrib["value"] = contrib["feature"].map(lambda f: display_value(f, patient))
    contrib["direction"] = np.where(contrib["shap"] > 0, "Raises score", "Lowers score")
    contrib = contrib.reindex(contrib["shap"].abs().sort_values(ascending=False).index)
    contrib = contrib.reset_index(drop=True)

    return Result(
        score=score,
        threshold=tau,
        flagged=score >= tau,
        base_logit=base,
        logit=logit,
        contributions=contrib,
        warnings=range_warnings(patient, art.config),
        latency_ms=latency,
    )


def display_value(feature, patient):
    v = patient.get(feature)
    if feature == "bmi" and (v is None or (isinstance(v, float) and np.isnan(v))):
        return "Not measured (estimated)"
    if feature in ("hypertension", "heart_disease"):
        return "Yes" if int(v) == 1 else "No"
    if feature == "smoking_status":
        return SMOKING_DISPLAY.get(v, str(v))
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)
