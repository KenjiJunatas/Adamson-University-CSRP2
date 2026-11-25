"""Runs the checks cited in DECISIONS.md and prints the evidence.
Usage: python scripts/check_decisions.py > docs/check_log.txt"""
import os, sys, time, json, hashlib
import numpy as np, pandas as pd, joblib, sklearn
from sklearn.preprocessing import OneHotEncoder
from sklearn.utils.class_weight import compute_class_weight
from sklearn.model_selection import train_test_split
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app")); import cdss_core as core
D = os.path.join(ROOT, "data", "healthcare-dataset-stroke-data.csv")
df = pd.read_csv(D); art = core.load_artifacts(os.path.join(ROOT, "artifacts")); cfg = art.config
print("C1 dataset sha256:", hashlib.sha256(open(D,'rb').read()).hexdigest())
print("C1 rows, cols:", df.shape, "| strokes:", int(df.stroke.sum()))
print("C2 stroke rows are the first rows of the file:", df.index[df.stroke==1].min(), "to", df.index[df.stroke==1].max())
X, y = df.drop(columns=["id","stroke"]), df.stroke
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print("C3 split:", len(Xtr), int(ytr.sum()), "/", len(Xte), int(yte.sum()))
print("C4 balanced class weights on training set:", compute_class_weight("balanced", classes=np.array([0,1]), y=ytr).round(4))
clf = art.pipeline.named_steps["classifier"]
print("C5 LR solver iterations used:", clf.n_iter_, "of max_iter", clf.max_iter, "(converged)" if clf.n_iter_[0] < clf.max_iter else "(NOT converged)")
print("C6 selected settings:", cfg["best_hyperparameters"], "| tau*:", cfg["frozen_threshold_tau"])
enc = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False).fit(pd.DataFrame({"g":["Female","Male","Female"]}))
print("C7 unseen 'Other' encodes as", enc.transform(pd.DataFrame({"g":["Other"]})).tolist(), "and 'Female' as", enc.transform(pd.DataFrame({"g":["Female"]})).tolist(), "-> identical")
print("C7 'Other' in training split:", bool((Xtr.gender=="Other").any()), "| in test split:", bool((Xte.gender=="Other").any()))
lat=[]
for _, r in df.sample(100, random_state=3).iterrows():
    p = {c: r[c] for c in core.INPUT_COLUMNS}; p["bmi"] = None if pd.isna(r.bmi) else float(r.bmi)
    t=time.perf_counter(); core.score_patient(art, p); lat.append((time.perf_counter()-t)*1000)
print(f"C8 latency per patient incl. SHAP: median {np.median(lat):.1f} ms, max {np.max(lat):.1f} ms")
sv = np.asarray(art.explainer.shap_values(art.pipeline[:-1].transform(Xte)))
logit = clf.decision_function(art.pipeline[:-1].transform(Xte))
gap = np.abs(np.ravel(art.explainer.expected_value)[0] + sv.sum(1) - logit).max()
print(f"C9 SHAP additivity max gap on test set: {gap:.2e}")
lin = (art.pipeline[:-1].transform(Xte) - art.background.mean(0)) * clf.coef_[0]
print(f"C9 SHAP equals coef x (x - background mean): max diff {np.abs(lin - sv).max():.2e}")
print("C10 versions:", "sklearn", sklearn.__version__, "| config saved with", cfg["library_versions"])
probs = art.pipeline.predict_proba(Xte)[:,1]
print(f"C11 test scores: min {probs.min():.3f} median {np.median(probs):.3f} max {probs.max():.3f}; mean score {probs.mean():.3f} vs true stroke rate {yte.mean():.3f}")
print("C12 hold-out metrics:", json.dumps(cfg["holdout_metrics"]), json.dumps(cfg["holdout_confusion"]))
