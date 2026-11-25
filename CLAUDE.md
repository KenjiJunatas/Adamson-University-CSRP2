# CLAUDE.md: rules for AI assistants on this project

Read this file before changing anything. Read `DECISIONS.md` for the reasons behind each rule.

## Project
- **Study:** "A Comparative Analysis of Logistic Regression and Random Forest for Stroke Prediction with Explainable AI Integration to Prototype an Assistive Clinical Decision Support System"
- **Group:** Ivan's Group (Chuyat, Hines, Junatas, Rellora), BS Computer Science, Adamson University
- **Deadline for the revised paper:** December 6, 2026
- **This folder:** the Streamlit prototype that uses the Logistic Regression model

## Data
- `data/healthcare-dataset-stroke-data.csv` (Kaggle Stroke Prediction Dataset)
  - SHA-256 `644d473b05d2797006bd94865e4f8bb057f0c721617911613c82c8fcfc707420`
  - 5,110 rows, 249 strokes
- **The label `stroke` means the patient has had a stroke.** It is not a future event.
- **The file is sorted:** strokes are rows 1–249. Always shuffle when splitting.
- **BMI** is missing for 201 rows. The pipeline's KNNImputer fills it in.

## Fixed method (do not change without the group's approval)
- Split: stratified 80/20, random_state 42. Cross-validation: StratifiedKFold(5, shuffle=True, random_state=42).
- Pipeline:
  - ColumnTransformer: StandardScaler on age, glucose, and BMI, plus OneHotEncoder(drop='first', handle_unknown='ignore') on the 7 categorical columns
  - then KNNImputer(weights='distance')
  - then LogisticRegression(class_weight='balanced', max_iter=1000)
- Grid search on ROC-AUC. The threshold τ\* minimises 10·FN + 1·FP on out-of-fold training predictions only.
- The test set is used once. Never tune anything on it.
- No SMOTE or other synthetic oversampling.
- Do not add other models to the prototype.

## App rules
- The app must call the saved pipeline. Never re-implement scoring.
- Show the score as a "cost-weighted relative risk score." It is not a probability.
- SHAP: use LinearExplainer with the Independent masker on the saved training background. Label it in log-odds units. Group one-hot columns back into the 10 original features.
- Wording:
  - Use "flag for follow-up" and "no flag."
  - Never use "diagnosis," "emergency," "acute," or "predicts future stroke."
- Store nothing on disk from the app. The session log stays in memory.

## Working rules
- Run `pytest -q` after every change. All tests must pass.
- When a decision changes, update `DECISIONS.md` and re-run `python scripts/check_decisions.py > docs/check_log.txt`.
- Report bugs and mismatches honestly, including ones in the thesis draft.
- Writing style: plain, simple English. No placeholders in anything meant for submission.
- References: IEEE style, and every link must open.
- Keep library versions pinned (`requirements.txt`) and matching the versions that saved the model.
