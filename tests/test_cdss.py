"""Checks for the CDSS prototype. Run: pytest -q"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
import cdss_core as core  # noqa: E402

ART_DIR = os.path.join(ROOT, "artifacts")
DATA = os.path.join(ROOT, "data", "healthcare-dataset-stroke-data.csv")


@pytest.fixture(scope="module")
def art():
    return core.load_artifacts(ART_DIR)


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(DATA)


def row_to_patient(r):
    p = {c: r[c] for c in core.INPUT_COLUMNS}
    p["bmi"] = None if pd.isna(r["bmi"]) else float(r["bmi"])
    return p


def test_app_score_matches_pipeline(art, df):
    """The app must return exactly what the saved pipeline returns."""
    sample = df.sample(200, random_state=0)
    direct = art.pipeline.predict_proba(sample.drop(columns=["id", "stroke"]))[:, 1]
    via_app = [core.score_patient(art, row_to_patient(r)).score for _, r in sample.iterrows()]
    assert np.allclose(direct, via_app, atol=1e-12)


def test_shap_additivity(art, df):
    """Base log-odds + sum of SHAP values = the patient's log-odds."""
    for _, r in df.sample(100, random_state=1).iterrows():
        res = core.score_patient(art, row_to_patient(r))
        assert abs(res.base_logit + res.contributions.shap.sum() - res.logit) < 1e-8
        # log-odds and score must agree
        assert abs(1 / (1 + np.exp(-res.logit)) - res.score) < 1e-10


def test_contributions_cover_all_ten_features(art, df):
    res = core.score_patient(art, row_to_patient(df.iloc[0]))
    assert sorted(res.contributions.feature) == sorted(core.PARENTS)


def test_flag_uses_frozen_threshold(art, df):
    tau = art.config["frozen_threshold_tau"]
    for _, r in df.sample(200, random_state=2).iterrows():
        res = core.score_patient(art, row_to_patient(r))
        assert res.flagged == (res.score >= tau)


def test_missing_bmi_is_imputed_not_crashing(art):
    p = dict(gender="Female", age=61.0, hypertension=0, heart_disease=0, ever_married="Yes",
             work_type="Self-employed", Residence_type="Rural", avg_glucose_level=202.21,
             bmi=None, smoking_status="never smoked")
    res = core.score_patient(art, p)
    assert 0.0 <= res.score <= 1.0
    assert not np.isnan(art.pipeline[:-1].transform(core.make_frame(p))).any()


def test_out_of_range_warning(art):
    p = dict(gender="Male", age=95.0, hypertension=1, heart_disease=0, ever_married="Yes",
             work_type="Private", Residence_type="Urban", avg_glucose_level=100.0,
             bmi=25.0, smoking_status="smokes")
    assert any("Age" in w for w in core.score_patient(art, p).warnings)


def test_holdout_metrics_reproduce(art, df):
    """Re-score the hold-out test set and confirm the config's numbers."""
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import confusion_matrix, roc_auc_score
    X, y = df.drop(columns=["id", "stroke"]), df["stroke"]
    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    probs = art.pipeline.predict_proba(X_test)[:, 1]
    tau = art.config["frozen_threshold_tau"]
    tn, fp, fn, tp = confusion_matrix(y_test, (probs >= tau).astype(int)).ravel()
    m = art.config["holdout_metrics"]
    assert round(roc_auc_score(y_test, probs), 4) == m["roc_auc"]
    assert round(tp / (tp + fn), 4) == m["recall_sensitivity"]
    if "holdout_confusion" in art.config:
        assert art.config["holdout_confusion"] == {"TP": tp, "FN": fn, "FP": fp, "TN": tn}


def test_dataset_fingerprint(art):
    import hashlib
    if "dataset_sha256" not in art.config:
        pytest.skip("config from notebook has no fingerprint")
    h = hashlib.sha256(open(DATA, "rb").read()).hexdigest()
    assert h == art.config["dataset_sha256"]


def test_works_with_notebook_style_config(tmp_path, art):
    """The app must also run with the notebook's config, which lacks the extra fields."""
    import shutil
    for f in (core.PIPELINE_FILE, core.BACKGROUND_FILE):
        shutil.copy(os.path.join(ART_DIR, f), tmp_path / f)
    cfg = json.load(open(os.path.join(ART_DIR, core.CONFIG_FILE)))
    for k in ["holdout_confusion", "cv_best_roc_auc", "oof_min_cost", "n_train",
              "n_train_stroke", "n_test", "n_test_stroke", "dataset_sha256", "training_ranges"]:
        cfg.pop(k, None)
    json.dump(cfg, open(tmp_path / core.CONFIG_FILE, "w"))
    a2 = core.load_artifacts(str(tmp_path))
    p = dict(gender="Male", age=67.0, hypertension=0, heart_disease=1, ever_married="Yes",
             work_type="Private", Residence_type="Urban", avg_glucose_level=228.69,
             bmi=36.6, smoking_status="formerly smoked")
    assert core.score_patient(a2, p).score == core.score_patient(art, p).score
