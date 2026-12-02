# Adamson-University-CSRP2
Computer Science Research Project 2

## Stroke Risk CDSS Prototype

A local Streamlit prototype for the study "A Comparative Analysis of Logistic Regression and Random Forest for Stroke Prediction with Explainable AI Integration to Prototype an Assistive Clinical Decision Support System" (Ivan's Group, Adamson University).

It loads the Logistic Regression pipeline, the frozen 10:1 cost threshold, and the SHAP background matrix that the group's Colab notebook exports. For each patient, it shows a flag (or no flag) and explains which details raised or lowered the score.

### Run it

**Easiest (Windows):** double-click `run_app.bat`. The first run sets everything up, which takes a few minutes. After that it opens straight away. On Mac or Linux, run `./run_app.sh`.

You need Python 3.11 or newer from python.org. Tick "Add python.exe to PATH" during install.

**Manual:**

```
python -m venv .venv
.venv\Scripts\activate            # Windows
source .venv/bin/activate         # Mac/Linux
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

The browser opens at http://localhost:8501. No internet is needed after install.

### Use your notebook's model

Copy these three files from `MyDrive/STROKE_PREDICTION_CDSS/artifacts/` into `artifacts/`, replacing the ones there:

- `optimal_stroke_pipeline.pkl`
- `shap_background_lr.pkl`
- `cdss_config.json`

Then run `pytest -q`. Install the same scikit-learn version that Colab used (it's listed in `cdss_config.json`). The app warns you if the versions differ.

To rebuild the included files instead: `python scripts/train_lr.py`.

### Folders

| Path | What it is |
|---|---|
| `app/streamlit_app.py` | The interface: three tabs (Screen a patient, Session log, About this model) |
| `app/cdss_core.py` | Loading, scoring, and SHAP logic, with no interface code |
| `artifacts/` | The model, the SHAP background, and the config |
| `scripts/train_lr.py` | The notebook's LR steps, for rebuilding the artifacts |
| `scripts/check_decisions.py` | Prints the evidence behind DECISIONS.md |
| `tests/test_cdss.py` | 9 tests |
| `tests/ui_clicktest.py` | Clicks every button in a real browser (25 checks) |
| `run_app.bat`, `run_app.sh` | One-click start |
| `docs/notebook_run/` | Full output and 13 figures from running the group's notebook end to end |
| `docs/NOTEBOOK_FIXES.md` | Three display fixes for the notebook |
| `data/` | The Kaggle Stroke Prediction Dataset CSV |
| `docs/screenshots/` | Screenshots of the app |
| `DECISIONS.md` | Every design decision and how it was checked |
| `docs/DESIGN_DECISIONS.md` | The study's and prototype's design choices and the reasons for each |
| `CLAUDE.md` | Rules for an AI coding assistant working on this project |

### Limits

- The label means the patient **has had** a stroke. The app flags people who resemble stroke patients. It does not forecast future strokes.
- The dataset's source is not disclosed, and it is not a Filipino sample.
- The score is a relative score from a class-weighted model. It is not a probability.
- This is a research prototype. It is not a medical device.

