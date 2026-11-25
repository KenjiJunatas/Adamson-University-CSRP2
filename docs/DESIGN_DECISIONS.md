# Design Decisions and Their Reasons

**Study:** A Comparative Analysis of Logistic Regression and Random Forest for Stroke Prediction with Explainable AI Integration to Prototype an Assistive Clinical Decision Support System

**Group:** Chuyat, Hines, Junatas, Rellora. BS Computer Science, Adamson University

This file explains what we chose in the study and in the prototype, and why we chose it.

---

## 1. Data

### 1.1 We used the Kaggle Stroke Prediction Dataset
- **Decision:** use `healthcare-dataset-stroke-data.csv` as published: 5,110 patient records, 12 columns, 249 stroke cases.
- **Why:** it is public, so anyone can check our work. Its fields (age, hypertension, heart disease, glucose, BMI, smoking, and others) are the kind of details a nurse or doctor collects at intake or routine screening.

### 1.2 We kept every patient record
- **Decision:** no rows were deleted, including the 201 records with a missing BMI.
- **Why:** only 4.87% of patients had a stroke. Deleting rows throws away rare stroke cases and can bias the data toward patients with complete records.

### 1.3 We dropped the `id` column
- **Why:** it is just a record number. It says nothing about the patient's health, and a model could memorise it.

### 1.4 "Unknown" smoking status is its own category
- **Decision:** we kept "Unknown" as a separate answer instead of filling it in or deleting it.
- **Why:** in real clinics, a missing smoking history can itself mean something, for example a patient who cannot answer or chose not to. Guessing a value would hide that.

### 1.5 The single "Other" gender record was kept
- **Decision:** keep the record, and set the encoder to `handle_unknown='ignore'` so the pipeline does not crash when a fold has never seen "Other."
- **Why:** it keeps all 5,110 records. The prototype itself offers only Male and Female, because one record is too little for the model to learn anything about "Other."

---

## 2. Splitting the data

### 2.1 Stratified 80/20 split with a fixed seed
- **Decision:** 80% training (4,088 patients, 199 strokes), 20% hold-out test (1,022 patients, 50 strokes), `stratify=y`, `random_state=42`.
- **Why:**
  - A plain random split could leave too few stroke cases in the test set. Stratifying keeps the same 95:5 ratio in both parts.
  - A fixed seed means anyone who reruns the code gets the same split.

### 2.2 Always shuffle
- **Why:** the file is sorted, with all 249 stroke cases in the first rows. Without shuffling, splits and folds would be badly unbalanced.

### 2.3 The test set is used exactly once
- **Why:** if we tuned anything (settings or threshold) using the test set, the final results would look better than they really are. Using it once gives an honest estimate of how the model handles new patients.

---

## 3. Preparing the data

### 3.1 Everything happens inside one scikit-learn Pipeline
- **Decision:** encoding, scaling, imputing and the model are wrapped in a single `Pipeline`.
- **Why:** this prevents data leakage. In every cross-validation fold, the means, standard deviations, categories and imputation neighbours are learned from the training folds only. The validation fold is never peeked at. This is also how the prototype works: it treats a new patient with only what it learned in training.

### 3.2 Order: encode and scale first, then impute, then the model
- **Why:** the KNN imputer finds similar patients by measuring distance. Without scaling first, glucose (up to about 272 mg/dL) and age (0 to 82) would swamp the other features in that distance.

### 3.3 Fill missing BMI with KNN imputation
- **Decision:** `KNNImputer(weights='distance')`, with k chosen from {3, 5, 7, 9} during tuning.
- **Why:**
  - It estimates a patient's BMI from the most similar patients. That keeps the link between BMI and related factors like age and glucose, which a simple mean or median would lose.
  - Closer neighbours count more (`weights='distance'`).
  - We tested a few odd values of k instead of fixing one, and let cross-validation pick.

### 3.4 One-hot encoding with `drop='first'`
- **Why:** Logistic Regression needs numbers. Dropping one category per feature avoids the "dummy variable trap," where the columns repeat each other and make the model's coefficients unstable.

### 3.5 Standard scaling of age, glucose and BMI
- **Why:** it helps Logistic Regression train well and keeps the KNN distances fair. Random Forest does not need scaling, but we applied the same steps to both models so the comparison is fair.

---

## 4. Handling class imbalance

### 4.1 Class weights instead of SMOTE
- **Decision:** `class_weight='balanced'` for both models. No SMOTE or any other synthetic oversampling.
- **Why:**
  - SMOTE creates fake patients by mixing real ones. In medical data, these mixtures can be combinations that do not exist in real people.
  - Class weights train on real patients only. They just make a missed stroke count more during training. On the training set, a stroke case weighs about 10.27 and a non-stroke case about 0.53.

### 4.2 We do not use accuracy as the main measure
- **Why:** a model that says "no stroke" for everyone would be 95% accurate and catch zero strokes.

### 4.3 A side effect we accept: scores are pushed up
- Class weighting makes the model act as if strokes were as common as non-strokes. Its scores therefore run much higher than the real stroke rate of about 5%.
- This does not hurt how well it ranks patients (ROC-AUC). It does mean the score must not be read as a real chance of stroke. Section 8.4 covers how the prototype handles this.

---

## 5. The two models

### 5.1 Logistic Regression: the transparent baseline
- **Why:**
  - It is the standard model in medical research.
  - Each feature has one coefficient, so its reasoning is easy to explain.
  - L2 regularisation (tuned through C) keeps it from overfitting and handles related features such as BMI and glucose.

### 5.2 Random Forest: the complex challenger
- **Why:** it can find non-linear patterns and interactions between features on its own. Comparing it with Logistic Regression answers the real question: does the extra complexity give a meaningful improvement?

### 5.3 Only these two models
- **Why:** the study is a focused comparison of a simple, explainable model against a complex one. Adding more models would blur that question.

---

## 6. Tuning

### 6.1 Grid search with stratified 5-fold cross-validation
- **Why:** each setting is judged on five different validation folds instead of one lucky split, so the chosen settings hold up better on new data.

### 6.2 Grid search picks settings by ROC-AUC
- **Why:** ROC-AUC measures how well the model ranks stroke patients above non-stroke patients at every possible cutoff. That makes it a fair way to pick settings before the cutoff is chosen.

### 6.3 Search space
| Part | Setting | Values tried |
|---|---|---|
| KNN imputer (both models) | number of neighbours (k) | 3, 5, 7, 9 |
| Logistic Regression | C (lower = stronger regularisation) | 0.01, 0.1, 1, 10, 100 |
| Logistic Regression | solver | lbfgs, liblinear |
| Random Forest | number of trees | 100, 200, 300, 500 |
| Random Forest | max depth | None, 10, 20, 30 |
| Random Forest | min samples to split | 2, 5, 10 |
| Random Forest | min samples per leaf | 1, 2, 4 |

**Chosen settings:**
- **Logistic Regression:** C = 0.01, lbfgs, k = 5.
- **Random Forest:** 300 trees, max depth 20, min samples split 2, min samples leaf 4, k = 7.

### 6.4 Learning curves for both models
- **Why:** they show whether a model is underfitting, overfitting, or would benefit from more data. They are drawn on the training set only, so the test set stays untouched.

---

## 7. Choosing the decision threshold

### 7.1 Not the default 0.50
- **Why:** 0.50 treats a missed stroke and a false alarm as equally bad. In screening, they are not.

### 7.2 A 10:1 cost rule
- **Decision:** pick the threshold τ\* that gives the lowest total of 10 × missed strokes + 1 × false alarms.
- **Why:** a missed stroke can mean lasting disability or death. A false alarm usually means a follow-up check. The false alarm cost is kept above zero so the threshold does not slide to 0, flagging everyone and overwhelming staff.

### 7.3 Threshold chosen on out-of-fold training predictions only
- **Why:** each training patient gets a score from a model that never saw them during fitting. This gives honest scores to set the threshold on, without touching the test set.

### 7.4 The threshold is frozen
- **Decision:** once chosen, τ\* is fixed and saved with the model. For Logistic Regression, τ\* = 0.65.
- **Why:** the threshold is applied to the test set and in the prototype exactly as chosen. Changing it later would quietly undo the cost rule.

---

## 8. How we judge the models

### 8.1 Metrics used
| Metric | Why we use it |
|---|---|
| Recall (sensitivity) | Share of stroke cases caught. The most important measure for screening. |
| Specificity | Share of non-stroke patients correctly left alone. Too low means too many false alarms. |
| Precision | Of the flagged patients, how many really had a stroke. Shows how much follow-up work a flag creates. |
| F2 score | Combines precision and recall, but counts recall twice as much, matching the screening priority. |
| ROC-AUC | How well the model ranks patients, at any cutoff. |
| Brier score | Checks how far the scores are from real chances. Needed because class weighting pushes scores up. |

### 8.2 Paired bootstrap for the comparison
- **Why:** two models can differ slightly just by chance. Resampling the test set many times gives 95% confidence intervals for the difference. If an interval includes 0, the difference is not significant.

### 8.3 Statistical tests before modelling
- **Decision:** Chi-square for categorical features. ANOVA for continuous features, with Kruskal-Wallis if ANOVA's assumptions fail.
- **Why:** they show which factors are linked to stroke in the raw data. We then compare this with what SHAP says the model relies on. If both agree, the model is likely learning real patterns and not quirks of the dataset.

### 8.4 Why Logistic Regression runs the prototype
Hold-out test results:

| Model | Recall | Specificity | Precision | F2 | ROC-AUC | 10:1 cost | Strokes caught | False alarms |
|---|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.74 | 0.849 | 0.201 | 0.482 | 0.842 | 277 | 37 of 50 | 147 |
| Random Forest | 0.74 | 0.808 | 0.165 | 0.436 | 0.823 | 317 | 37 of 50 | 187 |

- Both models catch the same 37 of 50 strokes. Logistic Regression does it with 40 fewer false alarms and a lower 10:1 cost.
- The bootstrap intervals for the differences include 0:
  - ROC-AUC: +0.018 [−0.007, +0.048]
  - F2: +0.045 [−0.018, +0.111]

  So Random Forest's extra complexity gives no significant gain.
- Random Forest's learning curve shows overfitting: training ROC-AUC near 1.00 against validation near 0.83. Logistic Regression's curves come together.
- Logistic Regression's explanations are simpler and exact, which suits a tool that has to explain itself to a clinician.

---

## 9. Explaining predictions (SHAP)

### 9.1 SHAP for both models
- **Why:** clinicians need to see why a patient was flagged, not just that they were. SHAP shows how much each detail pushed the score up or down, and the contributions add up exactly to the model's output.
- **Explainers:** LinearExplainer for Logistic Regression and TreeExplainer for Random Forest. Each is the fast, exact explainer built for that type of model.

### 9.2 The training set is the reference point
- **Decision:** LinearExplainer uses the Independent masker with the training data as background.
- **Why:** each explanation compares the patient with the average training patient. That is a clear and stable reference.

### 9.3 Explanations are shown in log-odds
- **Why:** this is the scale on which Logistic Regression actually adds up its evidence, so the contributions add up exactly. The prototype labels the axis so nobody reads them as percentages.

### 9.4 One bar per original detail
- **Decision:** the one-hot columns are added back together. For example, the three smoking columns become one "Smoking status" bar.
- **Why:** the user enters 10 details, not 16 encoded columns. Adding them together is allowed because SHAP values add up.

### 9.5 Compare rankings only between models
- **Why:** the Logistic Regression values are in log-odds and the Random Forest values are in probability units. The sizes cannot be compared directly, but the order of importance can.

---

## 10. The prototype

### 10.1 Streamlit, run locally
- **Why:** it turns a Python model into a working web form quickly. It also runs on one laptop with no internet or server, which suits a prototype and keeps patient details on that machine.

### 10.2 The app calls the saved pipeline
- **Decision:** the app loads the exact pipeline and threshold exported by the notebook and calls it. It never recomputes the model by itself.
- **Why:** this guarantees the app gives the same answer as the model in the paper. A hand-copied version could drift.

### 10.3 The model is loaded once and kept in memory
- **Why:** Streamlit reruns the whole script on every click. Caching with `st.cache_resource` keeps each check fast. The study's target is under 50 ms per patient.

### 10.4 "Cost-weighted relative risk score," not a probability
- **Why:** because of class weighting (Section 4.3), the score is not a real chance of stroke. The app shows it next to the threshold. It also says plainly how often a flag was right on the test set: 37 of 184 flags, about 20%.

### 10.5 "Flag for follow-up" and "no flag"
- **Why:**
  - In this dataset, `stroke = 1` records that the patient has had a stroke. It is not a forecast.
  - The tool supports a clinician's judgement and does not replace it.
  - The app therefore avoids words like "diagnosis" or "predicts future stroke."

### 10.6 Age is entered in whole years
- **Why:** patients and intake forms give age in whole years, and decimals in the box only caused confusion. The trade-off is that infants under 1 year are entered as 0.

### 10.7 "BMI not measured" option
- **Why:** BMI is not always available at intake. Ticking the box sends a blank BMI, and the pipeline's own KNN imputer estimates it, the same way it handled the 201 missing values in training.

### 10.8 Warning when values fall outside the training range
- **Why:** the model has never seen an age, glucose level or BMI beyond what was in the data, for example age above 82. The score is still shown, but the user is told to treat it with care.

### 10.9 Sex options are Male and Female only
- **Why:** there was only one "Other" record, so the model learned almost nothing about that group.

### 10.10 Example buttons use real dataset records
- **Why:** records 9046, 51676 and 60148 are copied exactly from the file, so the panel can check them against the dataset. Made-up patients could not be checked.

### 10.11 Nothing is saved to disk
- **Why:** health data should not be stored by a prototype. The session log lives in memory, and the user can download it as a CSV if needed.

### 10.12 Warning if library versions differ
- **Why:** a saved scikit-learn model can break or give different results in another version. Versions are pinned in `requirements.txt`, and the app warns if they do not match.

### 10.13 One-click start
- **Why:** `run_app.bat` (Windows) and `run_app.sh` (Mac/Linux) let a panel member or groupmate run the app without knowing Python. They set everything up, run the tests, and open the app in the browser.

---

## 11. Things we chose not to do

| Not done | Reason |
|---|---|
| SMOTE or other synthetic patients | Fake patient mixtures can be medically unrealistic (Section 4.1). |
| Accuracy as the main measure | It hides how many strokes are missed (Section 4.2). |
| Tuning on the test set | It would make the results look better than they are (Section 2.3). |
| A 0.50 cutoff | It ignores that a missed stroke is worse than a false alarm (Section 7.1). |
| Deleting rows with missing BMI | It wastes rare stroke cases (Section 1.2). |
| More models in the prototype | The study compares two models. The prototype uses the one that fits screening better (Section 8.4). |
| Saving patient data | Not appropriate for a prototype handling health details (Section 10.11). |
