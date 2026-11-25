"""Train the Logistic Regression pipeline and export the three CDSS artifacts.

This script repeats the Logistic Regression steps of the group's Colab notebook
(stroke_prediction_cdss_master_pipeline.py) so the prototype can be built and
tested outside Colab. The method is unchanged:

  * stratified 80/20 split, random_state = 42
  * Pipeline: ColumnTransformer(StandardScaler + OneHotEncoder(drop='first',
    handle_unknown='ignore')) -> KNNImputer(weights='distance') ->
    LogisticRegression(class_weight='balanced')
  * GridSearchCV over imputer__n_neighbors, C and solver, scoring = ROC-AUC,
    StratifiedKFold(5, shuffle=True, random_state=42)
  * out-of-fold 10:1 cost threshold (tau*) on the training set only
  * one evaluation on the 20% hold-out test set

Outputs (same names as the notebook, so either source works with the app):
  artifacts/optimal_stroke_pipeline.pkl
  artifacts/shap_background_lr.pkl
  artifacts/cdss_config.json

Usage:
  python scripts/train_lr.py --data data/healthcare-dataset-stroke-data.csv
"""

import argparse
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
C_FN, C_FP = 10, 1

CONTINUOUS = ["age", "avg_glucose_level", "bmi"]
CATEGORICAL = [
    "gender",
    "hypertension",
    "heart_disease",
    "ever_married",
    "work_type",
    "Residence_type",
    "smoking_status",
]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_pipeline():
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), CONTINUOUS),
            (
                "cat",
                OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                CATEGORICAL,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("preprocessor", pre),
            ("imputer", KNNImputer(weights="distance")),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced", max_iter=1000, random_state=RANDOM_STATE
                ),
            ),
        ]
    )


def best_threshold(y, probs):
    thresholds = np.arange(0.00, 1.01, 0.01)
    costs = []
    for tau in thresholds:
        tn, fp, fn, tp = confusion_matrix(y, (probs >= tau).astype(int)).ravel()
        costs.append(C_FN * fn + C_FP * fp)
    i = int(np.argmin(costs))
    return float(round(thresholds[i], 2)), int(costs[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/healthcare-dataset-stroke-data.csv")
    ap.add_argument("--out", default="artifacts")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.data)
    X = df.drop(columns=["id", "stroke"])
    y = df["stroke"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    grid = GridSearchCV(
        build_pipeline(),
        {
            "imputer__n_neighbors": [3, 5, 7, 9],
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__solver": ["lbfgs", "liblinear"],
        },
        scoring="roc_auc",
        cv=cv,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    oof = cross_val_predict(
        grid.best_estimator_, X_train, y_train, cv=cv, method="predict_proba", n_jobs=-1
    )[:, 1]
    tau, oof_cost = best_threshold(y_train.values, oof)

    model = grid.best_estimator_
    model.fit(X_train, y_train)

    probs = model.predict_proba(X_test)[:, 1]
    preds = (probs >= tau).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, preds).ravel()

    background = model[:-1].transform(X_train)
    names = [
        n.replace("num__", "").replace("cat__", "")
        for n in model.named_steps["preprocessor"].get_feature_names_out()
    ]

    config = {
        "winning_model": "Logistic Regression (L2-Regularized, Balanced)",
        "frozen_threshold_tau": tau,
        "clinical_cost_matrix": {"C_FN": C_FN, "C_FP": C_FP},
        "best_hyperparameters": grid.best_params_,
        "clean_feature_names": names,
        "holdout_metrics": {
            "roc_auc": round(float(roc_auc_score(y_test, probs)), 4),
            "f2_score": round(float(fbeta_score(y_test, preds, beta=2, zero_division=0)), 4),
            "recall_sensitivity": round(float(recall_score(y_test, preds)), 4),
            "specificity": round(float(tn / (tn + fp)), 4),
            "precision": round(float(precision_score(y_test, preds, zero_division=0)), 4),
            "brier_score": round(float(brier_score_loss(y_test, probs)), 4),
            "clinical_cost_10_to_1": int(C_FN * fn + C_FP * fp),
        },
        "library_versions": {
            "scikit_learn": sklearn.__version__,
            "shap": shap.__version__,
            "pandas": pd.__version__,
            "numpy": np.__version__,
            "joblib": joblib.__version__,
        },
        # Extra fields used by the prototype's "About this model" page.
        # The app works without them (the notebook's config does not have them).
        "holdout_confusion": {"TP": int(tp), "FN": int(fn), "FP": int(fp), "TN": int(tn)},
        "cv_best_roc_auc": round(float(grid.best_score_), 4),
        "oof_min_cost": oof_cost,
        "n_train": int(len(X_train)),
        "n_train_stroke": int(y_train.sum()),
        "n_test": int(len(X_test)),
        "n_test_stroke": int(y_test.sum()),
        "dataset_sha256": sha256(args.data),
        "training_ranges": {
            c: [round(float(X_train[c].min()), 2), round(float(X_train[c].max()), 2)]
            for c in CONTINUOUS
        },
    }

    joblib.dump(model, os.path.join(args.out, "optimal_stroke_pipeline.pkl"))
    joblib.dump(background, os.path.join(args.out, "shap_background_lr.pkl"))
    with open(os.path.join(args.out, "cdss_config.json"), "w") as f:
        json.dump(config, f, indent=4)

    print(json.dumps({k: config[k] for k in [
        "frozen_threshold_tau", "best_hyperparameters", "holdout_metrics",
        "holdout_confusion", "cv_best_roc_auc"]}, indent=2))


if __name__ == "__main__":
    main()
