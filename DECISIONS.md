# Decisions and checks

This file lists every decision made while building the stroke risk CDSS prototype, why it was made, and how it was checked. Each check has an ID (C1, C2, …) that matches a line in `docs/check_log.txt`. You can reproduce that file with:

```
python scripts/check_decisions.py > docs/check_log.txt
pytest -q
```

Last full check: November 25, 2026.
- 9 of 9 unit tests passed, and the UI click test passed 25 of 25.
- A fresh install from the zip worked.
- The full notebook ran end to end.
- Every ✅ below was re-checked. Every ⚠️ needs action by the group.

---

## A. Data

### A1. Use the Kaggle Stroke Prediction Dataset file as given
- **Decision:** use `healthcare-dataset-stroke-data.csv` unchanged. It has 5,110 rows, 12 columns, and 249 strokes.
- **Why:** it is the dataset named in the proposal and in the thesis draft.
- **Check (C1):** the SHA-256 fingerprint is `644d473b…0707420`. The row count and stroke count match the thesis. The fingerprint is stored in `cdss_config.json`, and `test_dataset_fingerprint` fails if a different file is used.
- **Status:** ✅ Checked.

### A2. Keep the "Other" gender row (follows the notebook)
- **Decision:** keep all 5,110 rows, the same as the notebook.
- **Check (C7):** with `drop='first'` and `handle_unknown='ignore'`, an unseen "Other" becomes all zeros, which is the same code as Female. The scikit-learn documentation confirms this: [unknown categories become all zeros](https://scikit-learn.org/1.8/modules/generated/sklearn.preprocessing.OneHotEncoder.html). In the final 80/20 split, "Other" falls in the training set, so the final model has a separate `gender_Other` column. It is only treated as Female in cross-validation folds where it lands in the validation part.
- **Status:** ⚠️ Works, but the thesis (Section 3.4.2) should say that an unseen "Other" is treated as Female, not "mapped cleanly." Dropping the row would be simpler. That is the group's choice, so the prototype does not change it.

### A3. The file is sorted by the label
- **Check (C2):** stroke cases are rows 1–249 of the file.
- **Decision:** every split and fold shuffles (`stratify=y`, `shuffle=True`, `random_state=42`), as the notebook does.
- **Status:** ✅ Checked. The split gives 4,088 / 199 and 1,022 / 50 (C3), matching thesis Table 4.1.

### A4. Example patients in the app are real dataset rows
- **Decision:** the three "Load an example" buttons use records 9046, 51676, and 60148, copied exactly from the file.
- **Why:** real rows can be checked by the panel. Made-up patients cannot.
- **Check:** the values were read directly from the CSV.
- **Status:** ✅ Checked. **Thesis error found:** Section 3.2.2 says record 51676 "did not suffer a stroke (Target = 0)." The file says `stroke = 1`. Fix the thesis.

---

## B. Model (copied from the notebook, not changed)

### B1. Only the Logistic Regression pipeline is used
- **Decision:** the prototype loads only the LR pipeline, as requested and as the notebook exports (`optimal_stroke_pipeline.pkl` = LR).
- **Status:** ✅ Same as the notebook, Section 5.3.

### B2. Same preprocessing, model, grid, and threshold as the notebook
- **Decision:** `scripts/train_lr.py` repeats the notebook's LR steps exactly:
  - Preprocessing: StandardScaler and OneHotEncoder, then KNNImputer, then LogisticRegression with `class_weight='balanced'` and `max_iter=1000`.
  - Grid: k = {3, 5, 7, 9}, C = {0.01, 0.1, 1, 10, 100}, solver = {lbfgs, liblinear}. Scored on ROC-AUC with stratified 5-fold cross-validation.
  - Threshold: the 10:1 cost threshold chosen on out-of-fold training predictions only.
  - Test set: used once.
- **Why:** this lets the app be built and tested here. The app reads the same three file names, so the notebook's own exported files can replace these.
- **Check:** `test_works_with_notebook_style_config` runs the app logic using a config that has only the notebook's fields. It gives identical scores.
- **Status:** ✅ Checked.

### B3. Class weights
- **Check (C4):** the training-set weights are 0.5256 for no stroke and 10.2714 for stroke. These match the thesis (≈ 0.53 and ≈ 10.27) and the scikit-learn formula. The documentation says the [balanced mode uses n_samples / (n_classes × bincount(y))](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.LogisticRegression.html).
- **Status:** ✅ Checked.

### B4. Training converged ("epochs")
- **Note:** Logistic Regression does not train in epochs. The lbfgs solver repeats until the loss stops improving, up to `max_iter=1000`.
- **Check (C5):** the final model stopped after **11 iterations**, well below 1,000, so it converged.
- **Status:** ✅ Checked.

### B5. Results of this run
- **Selected settings (C6):** C = 0.01, solver = lbfgs, k = 5. The threshold is **τ\* = 0.65**.
- **Hold-out results (C12):**
  - ROC-AUC 0.842, recall 0.74, specificity 0.849, precision 0.201, F2 0.482, Brier 0.167.
  - Confusion matrix: TP 37, FN 13, FP 147, TN 825.
- **Check:** `test_holdout_metrics_reproduce` re-scores the test set from the saved model and confirms these numbers.
- **Status:** ✅ Checked. If you run the notebook in Colab with different library versions, the numbers may differ slightly. Use the notebook's numbers in the thesis, and copy its three files into `artifacts/`.

---

## C. Prototype design

### C1. Streamlit web app, run locally
- **Decision:** a Streamlit app that runs on a laptop with no internet, as stated in thesis Section 3.10.
- **Status:** ✅ Matches the thesis.

### C2. Load the model once with `st.cache_resource`
- **Why:** Streamlit reruns the whole script on every click. The documentation says [st.cache_resource is the recommended way to cache ML models](https://docs.streamlit.io/develop/concepts/architecture/caching).
- **Status:** ✅ Used in `streamlit_app.py`.

### C3. Score = the saved pipeline's `predict_proba`, flagged when score ≥ τ\*
- **Decision:** the app does not re-implement any part of the model. It calls the saved pipeline.
- **Check:**
  - `test_app_score_matches_pipeline`: on 200 patients, the app's score equals the pipeline's score.
  - `test_flag_uses_frozen_threshold`: the flag uses ≥ τ\*.
- **Status:** ✅ Checked.

### C4. Call it a "risk score," not a probability
- **Why:** balanced class weights push the scores up.
- **Check (C11):** the mean test score is **0.341**, but the real stroke rate is **0.049**. The Brier score (0.167) is worse than always guessing 4.9%, which would score about 0.047.
- **Decision:**
  - The app shows the score only against τ\*.
  - It says plainly that the score is not a probability.
  - It explains how often a flag is right on the test set (37 of 184 flagged, 20%).
- **Status:** ✅ Checked. **Add to the thesis:** state in Chapter 4 that the Brier score is worse than the no-skill value of 0.047 because of class weighting. This supports, rather than weakens, the "relative risk score" wording already in Section 3.5.

### C5. SHAP with LinearExplainer and the training-set background
- **Decision:** use the same setup as notebook Section 5.1: `shap.LinearExplainer(model, shap.maskers.Independent(background, max_samples=len(background)))`. See the documentation for [LinearExplainer](https://shap.readthedocs.io/en/latest/generated/shap.LinearExplainer.html) and the [Independent masker](https://shap.readthedocs.io/en/latest/generated/shap.maskers.Independent.html).
- **Check (C9):**
  - Base log-odds plus the SHAP values equals the patient's log-odds, with a maximum gap of 1.1 × 10⁻¹⁵.
  - The SHAP values equal coefficient × (value − background mean) exactly.
  - `test_shap_additivity` checks 100 patients.
- **Status:** ✅ Checked.

### C6. Show SHAP per original feature, not per one-hot column
- **Decision:** add up the one-hot columns for each feature. For example, the three smoking columns become one "Smoking status" bar.
- **Why:** a clinician enters 10 details, not 16 encoded columns. Summing is valid because SHAP values add up.
- **Check:** `test_contributions_cover_all_ten_features`.
- **Status:** ✅ Checked. This is the same grouping as the notebook's triangulation table (Section 5.2).

### C7. Label SHAP in log-odds units
- **Why:** LinearExplainer explains the model's log-odds, not the score. The app says so on the chart axis and shows the full sum (base + contributions = patient log-odds).
- **Status:** ✅ Checked by C9.

### C8. BMI can be left blank
- **Decision:** a "BMI not measured" box sends a blank BMI to the pipeline. The pipeline's own KNNImputer fills it in.
- **Check:** `test_missing_bmi_is_imputed_not_crashing`. Example record 51676 has no BMI and scores normally.
- **Status:** ✅ Checked.

### C9. Warn when inputs are outside the training range
- **Decision:** warn if age, glucose, or BMI is outside the training minimum to maximum (for example, age 0.08–82). The score is still shown.
- **Check:** `test_out_of_range_warning`.
- **Status:** ✅ Checked.

### C10. Sex options are only Male and Female
- **Why:** there is only one "Other" record, so the model learned almost nothing about it (see A2).
- **Status:** ✅ Design choice. It is stated in this file.

### C11. Warn if library versions don't match
- **Decision:** if the scikit-learn that saved the model differs from the one running the app, show a warning.
- **Why:** scikit-learn warns that loading a pickled model in another version can fail or change results.
- **Check (C10):** this build uses 1.9.1 for both saving and running.
- **Status:** ✅ Checked.

### C12. Speed
- **Check (C8):** scoring plus SHAP takes a **median of 13 ms** per patient (maximum 27.5 ms, over 100 patients). That's under the thesis target of 50 ms (Section 3.10.1). It was measured on this build machine, so it should be re-measured on your laptop for Chapter 4.
- **Status:** ✅ Checked.

### C13. Session log stays in the browser only
- **Decision:** the log is kept in Streamlit session state and can be downloaded as a CSV. Nothing is written to disk.
- **Why:** health data should not be saved by a prototype.
- **Status:** ✅ Design choice.

### C14. Wording: "flag for follow-up," not "diagnosis" or "emergency"
- **Why:** the label records past stroke. The app does not use the words "acute," "emergency," or "predicts future stroke." The sidebar and the About page state the limits.
- **Status:** ✅ Design choice, matching the earlier thesis review.

### C15. BMI box greys out when "BMI not measured" is ticked
- **Problem found:** the BMI box still showed 27.00 when the tick was on. The app ignored that value, but it looked as if it was used.
- **Decision:** move the tick box above the form, so ticking it disables the BMI box straight away. Inside a Streamlit form, widgets only update when the form is submitted.
- **Check:** the UI click test confirms "BMI box disabled when ticked" and "enabled again after unticking."
- **Status:** ✅ Fixed and checked.

### C16. Session log stores a missing BMI as empty, not as text
- **Problem found:** the server log showed Arrow conversion tracebacks, because the BMI column mixed numbers with blank text.
- **Decision:** store a missing BMI as NaN. The CSV still shows it as blank.
- **Check:** after the fix, the server log has 0 tracebacks and 0 warnings across a full click test. The CSV check "BMI blank for missing-BMI patient" passes.
- **Status:** ✅ Fixed and checked.

### C17. Replace the outdated `use_container_width`
- **Problem found:** Streamlit 1.67 warns that `use_container_width` is outdated and says to use `width="stretch"` or `width="content"`.
- **Decision:** switched every call to `width=`.
- **Check:** the server log shows 0 deprecation warnings.
- **Status:** ✅ Fixed and checked.

### C18. One-click start scripts
- **Decision:** add `run_app.bat` (Windows) and `run_app.sh` (Mac/Linux). They create the environment on first run, install the pinned packages, run the tests, then open the app.
- **Check:** unzipped into an empty folder and ran `run_app.sh` from scratch. It installed the packages, 9 of 9 tests passed, the app started, and the UI click test passed 25 of 25 against it. `run_app.bat` uses the same steps, but it could not be run here because this build machine is Linux.
- **Status:** ✅ Checked (`.sh`); ⚠️ `.bat` not run on Windows yet.

### C19. Full UI click test
- **Decision:** add `tests/ui_clicktest.py`. It clicks every button and tab in a real browser and checks 25 things:
  - the three examples and their expected flags
  - the BMI box disabling and re-enabling
  - the out-of-range warning
  - Clear form
  - the session log rows and CSV download, and Clear log
  - the About page
  - no error boxes
  - no banned wording ("emergency," "acute," "predicts future")
- **Check:** 25 of 25 passed on the build copy and on the fresh install.
- **Status:** ✅ Checked.

### C20. Age is entered in whole years
- **Decision:** the Age box accepts whole numbers only (0 to 110, step 1). The example buttons and Clear form load whole-number ages. The pipeline still receives age as a number, so the model is unchanged.
- **Why:** patients and intake forms give age in whole years, and the decimals shown before (for example 55.00) only caused confusion.
- **Trade-off:** infants under 1 year (the dataset has ages such as 0.08) are entered as 0.
- **Check:** `pytest -q` passed 9 of 9. A Streamlit AppTest run confirmed the box shows 55 by default and 67 for example 9046, a typed 72 is sent to the model as 72.0, and scoring shows no errors.
- **Status:** ✅ Checked.

### C21. Clinical wording from the validating physician
- **Decision:** the app uses the validating physician's terms. "Average glucose" became "Average blood glucose level." Smoking status now shows "Non-smoker," "Former smoker" and "Current smoker" instead of "Never smoked," "Formerly smoked" and "Currently smokes." The session log columns use the same readable labels.
- **Why:** these are the terms clinicians use with patients and in records, so the screen reads the way a doctor expects.
- **Scope:** display only. The model still receives the dataset's own values ("never smoked," "formerly smoked," "smokes," "Unknown"), so the pipeline, threshold and every result are unchanged.
- **Check:** `pytest -q` passed 9 of 9. A browser check confirmed the new dropdown options, the field label, the SHAP bar labels, the explanation sentence and the session log headers.
- **Status:** ✅ Checked.

---

## E. Full notebook run (all 5 phases)

### E1. The group's notebook was run end to end
- **Decision:** run `stroke_prediction_cdss_master_pipeline.py` outside Colab to check that it works and to get its real outputs.
  - Only three lines were changed: the Google Drive mount was removed, the folder path was changed, and figures were saved to files instead of shown on screen.
  - The patched copy is `docs/notebook_run/run_notebook_locally.py`.
- **Check:** it ran with no errors in about 22 minutes on 2 CPU cores. Most of that was the Random Forest grid (2,880 fits). All 13 figures and all tables are in `docs/notebook_run/`.
- **Status:** ✅ Checked.

### E2. The prototype's model is identical to the notebook's
- **Check:**
  - The notebook's `optimal_stroke_pipeline.pkl` and the prototype's give the same score for all 5,110 patients (maximum difference 0.0).
  - The SHAP background matrices are identical.
  - Every field in the notebook's `cdss_config.json` matches the prototype's config. The prototype's config also has extra fields (confusion matrix, dataset fingerprint, training ranges) that the About page uses.
- **Status:** ✅ Checked.

### E3. Notebook results (for Chapter 4)

| Model | τ\* | Recall | Specificity | Precision | F2 | ROC-AUC | Brier | 10:1 cost | TP / FN / FP / TN |
|---|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.65 | 0.74 | 0.8488 | 0.2011 | 0.4818 | 0.8420 | 0.1670 | 277 | 37 / 13 / 147 / 825 |
| Random Forest | 0.40 | 0.74 | 0.8076 | 0.1652 | 0.4363 | 0.8233 | 0.0928 | 317 | 37 / 13 / 187 / 785 |

- **Paired bootstrap (LR − RF):**
  - ROC-AUC difference +0.018 [−0.007, +0.048]. F2 difference +0.045 [−0.018, +0.111].
  - **Both intervals include 0, so there is no significant difference.**
- **Best settings:**
  - LR: C = 0.01, lbfgs, k = 5.
  - RF: 300 trees, max_depth 20, min_samples_leaf 4, min_samples_split 2, k = 7.
  - Cross-validation ROC-AUC: LR 0.8395, RF 0.8306.
- **Both models catch the same 37 of 50 strokes.** LR does it with 40 fewer false alarms.
- **Status:** ✅ Checked. All values come from `docs/notebook_run/notebook_output.txt`.

### E4. Extra checks on the notebook's claims
- **TreeSHAP additivity for RF** (thesis Section 3.9): re-fitted with the notebook's best settings, the maximum gap is 4.5 × 10⁻¹⁵. ✅ The claim holds.
- **Both Brier scores are worse than guessing:** always guessing the training stroke rate gives 0.0465. LR scores 0.167 and RF scores 0.093. ⚠️ Say this in Chapter 4 (see C4).
- **RF overfits:** training ROC-AUC is about 1.00 against validation about 0.83 (`fig_05_learning_curves.png`). LR's curves meet. ⚠️ Report this in Chapter 4.3.
- **Waterfall and force plots show scaled values** ("1.666 = age"). ⚠️ The fix is in `docs/NOTEBOOK_FIXES.md`, and the corrected figure is `fig_12b_shap_waterfall_lr_fixed.png`.
- **"Test Row #231" is a position, not an id.** The patient is id 20463. ⚠️ The fix is in `docs/NOTEBOOK_FIXES.md`.
- **The triangulation table mixes units** (LR in log-odds, RF in probability). ⚠️ Compare ranks only. See `docs/NOTEBOOK_FIXES.md`.

---

## D. Open items for the group

1. ~~Run the notebook and copy its files into `artifacts/`.~~ Done here (E1, E2). If you re-run it in Colab with different library versions, copy the three new files into `artifacts/` and run `pytest -q`.
2. Fix thesis Section 3.2.2: record 51676 has stroke = 1.
3. Add the Brier score finding (C4, E4) to Chapter 4.
4. Reword thesis Section 3.4.2 on "Other" (A2).
5. Apply the three notebook fixes in `docs/NOTEBOOK_FIXES.md`, and report the RF overfitting in Chapter 4.3.
6. On your own Windows laptop, double-click `run_app.bat` (C18). Then re-measure the speed for Chapter 4.6.
