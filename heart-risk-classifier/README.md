# Heart Risk Classifier

A completed college machine learning project using the **original UCI Heart Disease data**, with reproducible training, nested evaluation, a Streamlit interface, and SHAP explanations of the exact saved predictor.

The outcome is **recorded coronary heart disease presence**, not future heart attacks or ten-year risk. This is an educational demonstration, not a diagnostic tool.

## Run the application

The trained models, original dataset snapshot, experiment records, and executed notebook are included. From this folder:

```bash
# The environment created during implementation is ready to use locally:
source .venv/bin/activate
streamlit run app.py
```

Open the local URL printed by Streamlit. Enter measurements or choose a clearly labeled public-dataset example. The app does not save entered measurements.

Local user-test packets and clinical-source materials are excluded from Git with `.gitignore`; they are not needed to run the application. The app’s demonstration examples are stored separately under `tests/uci-nested-v1/`.

The interface follows the selected first design: a teal sidebar, grouped measurement form, and a separate result panel with the model score, classification, and SHAP explanation. **Recall and accuracy appear only in Model performance**, not on the assessment screen. The project report remains a local document and is not displayed or offered for download in the app. Inputs stack on narrow screens; fonts and icons are bundled locally for offline use.

For a new computer, use **Python 3.12** and the tested dependency lock:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python -m pytest -q
streamlit run app.py
```

`requirements.txt` describes runtime dependency ranges; `requirements-dev.txt` adds testing/notebook tools. `requirements-lock.txt` pins the complete tested environment, including development tools. The saved models check Python major/minor and exact NumPy/pandas/scikit-learn versions; use the lock when loading them. Model files are trusted local Python pickle artifacts, not upload inputs.

## Deploy on Streamlit Community Cloud

Push the application and its runtime files to GitHub, then create an app at [share.streamlit.io](https://share.streamlit.io/). Select this repository, the deployed branch, and `heart-risk-classifier/app.py` as the main file. Use Python 3.12 if prompted. Keep `requirements.txt`, `artifacts/uci-nested-v1/`, and `tests/uci-nested-v1/` in the repository: the app needs the dependencies, saved models, evaluation metrics, figures, and demo examples. Do not commit `.venv/`, credentials, or local `user-test-reports/`; those materials are not used by the app.

## Measured results

Run `uci-nested-v1`: 303 real Cleveland records, 139 positive and 164 negative. Two predeclared runs of 5-fold outer CV; model, features, calibration, and operating threshold selected inside 4-fold inner CV. Each repeat evaluates the same patients once; repeated predictions are not additional independent patients.

| Input mode / operating policy | Accuracy | Recall | Specificity | Precision | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full, recall-focused threshold selection | 78.2% | 88.1% | 69.8% | 71.3% | 0.907 |
| Full, default threshold 0.50 | 85.5% | 81.3% | 89.0% | 86.3% | 0.907 |
| Reduced, recall-focused threshold selection | 74.1% | 87.4% | 62.8% | 66.6% | 0.859 |
| Reduced, default threshold 0.50 | 77.4% | 74.8% | 79.6% | 75.6% | 0.859 |

These are means of per-repeat pooled held-out metrics. **Accuracy above 90% was not reached. Held-out recall of 90% was not reached either**, even though inner selection targeted it. No split or target was changed to improve the headline.

For full mode at the selected operating points, conditional patient-cluster bootstrap 95% intervals are **73.8–82.7% accuracy** and **82.3–93.1% recall**. These intervals condition on the fitted CV runs; they do not measure every source of training uncertainty. The historical prototype already used Cleveland, so this is revised internal evaluation, not independent clinical validation.

The final demonstration models are regularized Logistic Regression pipelines selected on all Cleveland development data after evaluation: full threshold **0.2409**, reduced threshold **0.3220**. Their selection scores are development evidence, not fresh test scores. Logistic Regression, Random Forest, calibrated RBF SVM, and Gradient Boosting all had the same bounded search policy.

**External generalization is limited.** Under a complete-input policy, reduced mode has 95 eligible Hungarian records (77.9% accuracy, 97.1% recall, **29.6% specificity**) and 64 eligible VA records (85.9% accuracy, 100% recall, **10.0% specificity**). Many false positives remain. Only one record per center qualifies for full mode; that is insufficient evidence. Switzerland has zero recorded cholesterol in all rows, making it incompatible with both modes. Exclusions introduce selection bias; see the report for denominators, intervals, and all exclusion reasons.

- [Project report](PROJECT_REPORT.md)
- [Detailed experiment report](tests/uci-nested-v1/FINAL_REPORT.md)
- [Model card](tests/uci-nested-v1/MODEL_CARD.md)
- [Executed notebook](notebooks/01_data_and_model.ipynb)
- [Original implementation plan](IMPLEMENTATION_PLAN.md)
- [Data attribution and provenance](data/README.md)

## Inputs and model modes

| Group | Inputs |
| --- | --- |
| Clinical | Age, recorded sex, chest-pain category, resting blood pressure |
| Blood | Total cholesterol, fasting blood sugar >120 mg/dL |
| Resting ECG | Original resting ECG category |
| Exercise test | Maximum achieved heart rate, exercise angina, ST depression, peak ST slope |
| Specialized tests, optional | `ca`: vessels colored by fluoroscopy; `thal`: thallium stress-test result |

Full mode uses all 13 predictors. If either specialized result is unknown, a **separately trained 11-input reduced model** is used. Required clinical, blood, resting ECG, and exercise measurements must still be available. A missing test is never replaced with a normal result. `ca` and `thal` are not echocardiography or thalassemia measurements.

Original UCI category coding is enforced: chest pain 1–4; slope 1–3; `thal` 3/6/7. Units are shown in the form. ST depression is labeled using the original UCI scale rather than assuming an undocumented unit. Values outside the observed training range are flagged; those ranges are not clinical normal ranges.

The app shows an estimated score, operating decision and threshold, selected mode, and SHAP contributions. Results at or above the saved mode-specific threshold show **Possible heart disease flagged**; results below it show **Heart disease not flagged by the model**. A negative result does not rule out disease or confirm health. The percentage is not accuracy, heart-damage severity, or a prediction of future disease. Contributions explain associations in the model relative to training background, not causes of disease. Unvalidated Low/Medium/High clinical labels are disabled; the target is binary.

## Reproduce training and evaluation

The cached official data is loaded offline and SHA-256 verified. Network access is needed only if acquiring an absent snapshot:

```bash
python data_prep.py --download --audit
python evaluate.py --nested-cv
python train.py --fit-final
python evaluate.py --external
python evaluate.py --diagnostics
python evaluate.py --report
python -m pytest -q
```

The included run resumes completed evaluation folds and preserves its final models and external results. For a **new reproduction**, copy `config.json`, change its `run_id` (for example to `uci-reproduction-1`), then pass `--config your-config.json` to each evaluate/train command above. Keep every other setting unchanged for a comparable reproduction. Expect thousands of fits; runtime depends on CPU. Searches use four workers, with each estimator restricted to one worker. Do not delete the original report to conceal a prior run.

The original policy uses 48 fixed configurations across four families per mode, seeds 42/137, fold-local median/mode imputation, optional three-feature engineering, optional sigmoid calibration, and no resampling. It maximizes inner accuracy subject to recall ≥0.90 and specificity ≥0.60, with a predeclared 0.01 accuracy tolerance for simpler models. If infeasible, it records a fallback using F2 and the specificity floor. Those are experimental choices, not validated medical requirements.

## Notebook

The committed notebook has been executed and can be read without starting a kernel. To execute it locally with the project environment:

```bash
python -m ipykernel install --prefix .venv --name heart-risk-classifier --display-name 'Heart Risk Classifier (.venv)'
python execute_notebook.py
```

It calls the same data/inference modules as the app and reads saved evaluation evidence. It supports launch from the repository, project, or notebook directory. For an interactive Jupyter installation, select the registered project kernel.

## Project files

| File or folder | Purpose |
| --- | --- |
| `schema.py`, `data_prep.py` | Validated original feature/target contract; explicit download, offline cache, audit |
| `modeling.py`, `features.py`, `splitting.py` | Serializable fold-local predictors and group-safe partitions |
| `selection.py`, `metrics.py`, `evaluate.py` | Nested selection, operating thresholds, honest metrics and uncertainty |
| `train.py` | Final refitting and versioned artifacts |
| `predict.py`, `explain.py`, `app.py` | Shared raw-input inference, exact-predictor SHAP, local interface |
| `diagnostics.py`, `reporting.py` | Learning/shuffled-label checks, figures, report, model card |
| `config.json` | Frozen evaluation policy and search budget |
| `artifacts/current.json` | Selected completed run |
| `artifacts/legacy/` | Original prototype artifacts, preserved and unused |
| `tests/uci-nested-v1/` | Saved partitions, predictions, candidates, thresholds, metrics, figures and reports used by the app |
| `tests/` | Data, leakage, selection, inference, explanation, artifact, metric and app checks |

Large threshold tables use lossless `.csv.gz` compression and can be read directly with `pandas.read_csv`. The submission also includes a [presentation outline](PRESENTATION.md) and [implementation/validation record](IMPLEMENTATION_STATUS.md).

The original prototype's reports and scores are preserved as historical evidence. Its full-data imputation, restricted RF/ensemble choice, incorrect medical labels, and explanation representation bug have been replaced. The supplied Scientific Reports comparison is marked [retracted by its publisher](https://www.nature.com/articles/s41598-025-93675-1); it is not used as supporting evidence.
