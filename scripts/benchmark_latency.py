"""Latency benchmark for the CDSS prototype (thesis Section 4.6).

Times the same call the app makes for one patient: core.score_patient,
which runs the saved pipeline (encoding, scaling, KNN imputation, Logistic
Regression) and the SHAP LinearExplainer. Uses all 1,022 hold-out test
patients, one at a time, after a short warm-up.

Usage: python scripts/benchmark_latency.py > docs/latency_benchmark.txt
"""
import os, sys, time, platform
import numpy as np, pandas as pd, sklearn, shap
from sklearn.model_selection import train_test_split

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "app"))
import cdss_core as core

art = core.load_artifacts(os.path.join(ROOT, "artifacts"))

df = pd.read_csv(os.path.join(ROOT, "data", "healthcare-dataset-stroke-data.csv"))
X, y = df.drop(columns=["id", "stroke"]), df.stroke
_, Xte, _, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

patients = []
for _, r in Xte.iterrows():
    p = {c: r[c] for c in core.INPUT_COLUMNS}
    p["bmi"] = None if pd.isna(r.bmi) else float(r.bmi)
    patients.append(p)

for p in patients[:20]:          # warm-up, not timed
    core.score_patient(art, p)

full, score_only = [], []
for p in patients:
    t = time.perf_counter(); core.score_patient(art, p); full.append((time.perf_counter() - t) * 1000)
    frame = core.make_frame(p)
    t = time.perf_counter(); art.pipeline.predict_proba(frame); score_only.append((time.perf_counter() - t) * 1000)

full, score_only = np.array(full), np.array(score_only)
missing = np.array([p["bmi"] is None for p in patients])

def row(name, a):
    return f"{name:<38} n={len(a):>4}  median {np.median(a):6.1f} ms  mean {a.mean():6.1f} ms  p95 {np.percentile(a, 95):6.1f} ms  max {a.max():6.1f} ms"

print("CDSS prototype latency benchmark")
print("Machine:", platform.node(), "|", platform.system(), platform.release(), "|", platform.processor())
print("CPU cores:", os.cpu_count(), "| Python", platform.python_version(), "| scikit-learn", sklearn.__version__, "| shap", shap.__version__)
print()
print(row("Score + SHAP explanation (full check)", full))
print(row("Score only (pipeline predict_proba)", score_only))
print(row("Full check, BMI given", full[~missing]))
print(row("Full check, BMI missing (imputed)", full[missing]))
print()
print(f"Checks under 50 ms: {(full < 50).sum()} of {len(full)} ({(full < 50).mean() * 100:.1f}%)")
