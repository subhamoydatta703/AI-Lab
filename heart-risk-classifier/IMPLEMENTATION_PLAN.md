# Heart Risk Classifier — implementation and completion plan

Prepared: 13 November 2026. Status: **planning document; implementation and new training have not been performed**.

## 1. Objective and honest success criteria

Complete the existing college project as a reproducible machine learning application using real, traceable patient data. Preserve Python, scikit-learn, Streamlit, and SHAP unless a measured need justifies changing the stack.

The task is **binary classification of recorded coronary heart disease presence**, with an explanatory model score. The UCI target is not a future heart attack outcome or a ten-year cardiovascular risk label. The project name can remain “Heart Risk Classifier,” but the README, app, and report must explain this distinction. [UCI dataset documentation](https://archive.ics.uci.edu/dataset/45/heart+disease)

The user's desired result is high accuracy together with good recall and other metrics, without overfitting. Translate that into the following policy **before running new experiments**:

| Criterion | Planned interpretation |
| --- | --- |
| Accuracy above 90% | Aspirational; report whether it occurs, never promise it or keep changing splits until it does |
| Positive-class recall | Development selection target: at least 0.90 |
| Specificity | Development selection floor: at least 0.60, so an almost always-positive classifier cannot win |
| Main selection objective | Maximize accuracy among configurations and thresholds meeting both development constraints |
| Additional evidence | Precision, F1, F2, balanced accuracy, ROC-AUC, average precision, probability quality, uncertainty, and error counts |
| Final acceptance | Reproducible, correctly evaluated work with explicit limitations; missing a performance target does not justify manipulating the evaluation |

The recall target and specificity floor are **project design choices**, not established medical operating requirements. They can be amended before experiments with a written reason, but must not be silently relaxed after seeing evaluation results. Report measured outer-fold and external performance even when it misses them. There is no evidence here establishing either a 90% achievable accuracy or a fixed 83–84% accuracy ceiling.

## 2. What was reviewed and what exists

Reviewed the following local sources:

- `../References_Related_Heart_Disease.md` — one file with this name was found; the request mentioned it twice.
- `README.md`, all six Python modules, `requirements.txt`, both artifact JSON files, and `notebooks/01_data_and_model.ipynb`.
- `../heart_disease_detection_project_approach.md` and `../project-heart-disease-detection.ipynb`.

The folder contains a functioning-looking prototype structure, a saved `artifacts/model.pkl`, and stored metrics. **The pickle was not loaded and the reported experiments were not independently reproduced during this review.** No local dataset CSV, automated tests, or dependency lockfile was found in the project. The root notebook points to a Kaggle-only `Hyper.csv` path and contains only initial loading cells; that data is not available locally and its provenance has not been verified.

Stored figures in `artifacts/model_metrics.json`:

| Existing result | Accuracy | Recall |
| --- | ---: | ---: |
| Logistic Regression CV | 0.8429 | 0.7834 |
| Tuned Random Forest CV | 0.8306 | 0.7921 |
| Soft-voting ensemble CV | 0.8346 | 0.7739 |
| Selected model, historical test, threshold 0.30 | 0.7705 | 1.0000 |

These are **stored historical claims**, not newly verified performance. The current JSON omits patient predictions, confusion matrix counts, split identifiers, dataset hashes, environment versions, and uncertainty, so it cannot substantiate the entire evaluation by itself.

## 3. Findings that must be fixed first

| Priority | Finding in the prototype | Required correction |
| --- | --- | --- |
| P0 | `train.prepare_data()` median-imputes the whole dataset before the train/test split | Fit imputers inside the estimator pipeline and inside every training fold |
| P0 | RF hyperparameters are selected using CV, then evaluated again on the same CV partition; fixed selected parameters also feed the OOF threshold step | Nest all selection inside an outer evaluation loop; inner selection results are not unbiased performance estimates |
| P0 | `choose_final_model()` compares only RF and voting, although LR has the highest stored CV accuracy | Allow every eligible candidate, including LR, to win using the same rule |
| P0 | A missing or malformed target becomes class 0 through `(NaN > 0).astype(int)` | Validate original labels before binarization; reject or explicitly quarantine invalid targets |
| P0 | `ca` and `thal` are presented as echocardiography/thalassemia inputs | Correct them to fluoroscopy vessel count and thallium stress-test result; separate resting ECG from exercise-test fields |
| P0 | Missing `ca`/`thal` inputs are replaced with healthy-looking constants `0`/`3` | Preserve unknown values; support optional specialized tests using a separately evaluated reduced model |
| P0 | Score percentiles are described as risk levels, with disease shares optimized and reported on the same OOF labels | Use explicitly illustrative score bands; independently evaluate any band summaries and avoid clinical meaning |
| P1 | No probability calibration assessment | Assess raw and sigmoid-calibrated candidates using training-only calibration and outer evaluation |
| P1 | `explain.py` passes encoded arrays to a kernel predictor that expects the raw named-column pipeline input | Explain the exact saved prediction function with a matching input representation |
| P1 | Explanation code can fall back to an RF ensemble member; it also assumes a non-RF model is an ensemble | Implement explicit supported paths, including LR; never explain a different predictor as if it were the displayed model |
| P1 | Model and separately saved preprocessor can diverge in future refactors | Persist one complete fitted prediction pipeline; derive transformations and feature names from that object |
| P1 | Notebook imports/paths depend on working directory; its example initializes engineered columns to zero | Use project-relative paths and the shared raw-input inference function |
| P1 | Online-first loading can silently change the training source; fallback accepts any matching CSV header | Introduce explicit dataset selection, schema validation, cached raw files, and provenance manifests |
| P1 | README promises an accuracy ceiling and confidence improvement without supporting evidence | Replace them with reproducible measurements and qualified conclusions |

The leakage and nested-evaluation changes follow the [scikit-learn pitfalls guidance](https://scikit-learn.org/stable/common_pitfalls.html) and [nested CV example](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

## 4. Real dataset strategy and provenance

### 4.1 Required primary dataset

Use the original **UCI Heart Disease Cleveland processed dataset**, available through `ucimlrepo.fetch_ucirepo(id=45)` or the official archive. UCI lists 303 records, 13 predictors, and missing values. Validate actual downloaded contents before recording local counts. The target mapping is `num == 0 → 0`, `num in {1,2,3,4} → 1`. [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease)

Official download: <https://archive.ics.uci.edu/static/public/45/heart+disease.zip>. The archive URL is supplied for implementation; its binary contents were not inspected during this planning review.

Implement a deliberate, one-time acquisition command. Subsequent training must use the validated cached snapshot without needing internet. Keep raw bytes unchanged; record URL, retrieval time, SHA-256, source cohort, parsing rules, original target coding, license/attribution, observed dimensions, and missing-value counts in `data/manifest.json`. Record transformations separately. Preserve the UCI attribution and citation requirements in `data/README.md`.

### 4.2 Separate-center evaluation

The original documentation lists Cleveland 303, Hungarian 294, Switzerland 123, and Long Beach VA 200 records: 920 in total **before local validation, exclusions, or overlap checks**. These are source-documented counts, not locally measured usable samples. [Original UCI documentation](https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/heart-disease.names)

For the first complete version, train/select using Cleveland and reserve the other centers for **separate external-cohort evaluation**. Do not pool all centers and then call a random split external validation.

Before external scoring:

1. Verify the official files, shared feature meanings, label definition, and category coding.
2. Audit missingness and invalid values without fitting transformations or selecting a model from external outcomes. Record which cohorts are compatible with each input mode.
3. Detect cross-cohort exact feature overlaps; keep overlap groups out of both training and evaluation simultaneously. Similar features do not prove identical patients, so document uncertainty where identifiers are unavailable.
4. Freeze the trained pipeline and threshold before using external labels for performance evaluation.
5. Report each center separately, including positive/negative counts, missingness, eligibility exclusions, all metrics, and intervals. If a cohort is incompatible, document why it was not scored rather than inventing substitutes or reporting a misleading result.

If larger-data training becomes a later experiment, use leave-one-center-out evaluation with tuning confined to the other centers. Once external results influence development, those centers become development evidence; do not keep describing them as untouched confirmation.

### 4.3 Dataset boundaries

- Do not use generated patients to inflate the real sample size.
- Do not combine Cleveland with unidentified Kaggle repackagings without proving provenance, label direction, and overlap. A larger CSV may contain repeated source records rather than new patients.
- Do not silently use `Hyper.csv`; first establish its actual origin and schema.
- Do not substitute UCI Heart Failure Clinical Records as additional coronary disease labels: its outcome is death during follow-up among heart failure patients, a different task. [UCI Heart Failure Clinical Records](https://archive.ics.uci.edu/dataset/519/heart+failure+clinical+records)
- No ECG-waveform deep learning, OCR, or echocardiogram-image processing is required. Those need different data, labels, and evaluation.

## 5. Input schema and medical terminology

Centralize the schema in `schema.py`; use it for the loader, app, inference, notebook, and tests. Preserve the original UCI coding rather than guessing how a third-party CSV was encoded.

| Feature | Meaning / representation |
| --- | --- |
| `age` | Age in years |
| `sex` | Recorded dataset category: 0 female, 1 male |
| `cp` | Chest pain: 1 typical, 2 atypical, 3 non-anginal, 4 asymptomatic |
| `trestbps` | Resting blood pressure, mmHg |
| `chol` | Total serum cholesterol, mg/dL; not a complete lipid profile |
| `fbs` | Fasting blood sugar greater than 120 mg/dL: 0/1 |
| `restecg` | Resting ECG category: 0 normal, 1 ST-T abnormality, 2 probable/definite LV hypertrophy |
| `thalach` | Maximum achieved heart rate during exercise, bpm |
| `exang` | Exercise-induced angina: 0/1 |
| `oldpeak` | Exercise-induced ST depression relative to rest |
| `slope` | Peak-exercise ST slope: 1 upsloping, 2 flat, 3 downsloping |
| `ca` | Number of major vessels colored by fluoroscopy, 0–3 |
| `thal` | Thallium test: 3 normal, 6 fixed defect, 7 reversible defect |

Source for feature definitions: [UCI variable documentation](https://archive.ics.uci.edu/dataset/45/heart+disease). Validate the unit displayed for `oldpeak` against the original documentation before retaining the prototype's “mm” label.

Reject unknown category codes and non-finite values; distinguish an invalid value from an explicitly missing measurement. Treat `?` as missing. Any rule converting zero to missing must be feature- and source-specific with a documented justification. Never infer a missing target. Do not automatically remove unusual but legitimate rows or clip them to improve accuracy.

Use training-fold distributions to flag extrapolation in the app; those ranges are data-support indicators, not clinical normal ranges. Do not silently force a user value to the nearest training value. Explain that the historical dataset represents particular clinical cohorts and does not establish performance for all populations.

### Input modes

Implement and evaluate these as separate workflows:

- **Full mode:** all 13 predictors, including specialized test results.
- **Reduced mode:** the remaining 11 predictors when `ca` and/or `thal` are unavailable; neither field is consumed by this model. It still needs exercise-test information and is not a routine blood-report-only model.

Both modes get their own selection, threshold, metrics, calibration assessment, and artifact identifier. Select the mode only from measurement availability, never from whichever model gives the preferred result. Full-mode UI requires both specialized values; incomplete specialized input routes to reduced mode. Missingness in historical source records is handled by training-fold imputation, but this must not be presented as a guarantee for users with whole missing reports.

Do not claim that extra inputs necessarily improve accuracy or individual confidence. Measure the difference on the same outer partitions. A future blood-and-clinical-only mode requires its own evaluation and is outside this completion scope.

## 6. Preprocessing and feature engineering

Build one raw-input scikit-learn pipeline per input mode:

```text
validated raw columns
    → fold-fitted imputation
    → optional deterministic feature engineering
    → ColumnTransformer (numeric scaling where useful; categorical one-hot encoding)
    → classifier
    → optional training-only probability calibration around the complete pipeline
```

Implementation details:

1. Use `SimpleImputer(strategy="median")` for continuous variables and `most_frequent` for categorical variables. Preserve column names/order through the intermediate steps. An entirely missing required predictor triggers a clear compatibility error rather than silently dropping its column.
2. Fit every learned transform on the relevant training fold. Apply the frozen transformation to its validation/evaluation rows.
3. Scale numeric inputs for LR/SVM; scaling is unnecessary for tree classifiers. Validate category domains before one-hot encoding so unsupported values are not silently accepted.
4. Initially use the raw feature set. Treat the existing engineered variables as experimental model choices, not medically validated measurements.
5. Compare raw-only against the existing small engineered set within inner selection. Keep an interaction only if selection supports it; record the ablation. Do not add hundreds of combinations or search clinical cutoffs against the full dataset.
6. Do not interpret the existing `n_risk_factors` sum as an established clinical risk score. Document its arbitrary construction if retained.
7. Begin without oversampling. Compare modest `class_weight` choices within training. If later needed, use categorical-aware resampling inside training folds only, as a separately documented experiment; never resample validation/test records.

Persist this complete fitted function. App and notebook submit raw inputs to it; neither independently rebuilds engineered values or imputes defaults.

## 7. Fair model search with a bounded budget

Keep all models in scikit-learn initially. Candidate families:

| Family | Initial bounded search space | Purpose |
| --- | --- | --- |
| Dummy classifiers | Most frequent and stratified; also report an always-positive reference | Establish accuracy and recall baselines |
| Logistic Regression | L2, `C ∈ {0.01, 0.1, 1, 10}`, class weight `None`/`balanced` | Strong, regularized baseline eligible to win |
| Random Forest | 200 trees, depth `{3,5,8,None}`, leaf size `{2,4,8}`, max features `sqrt`/`0.7`, weight `None`/`balanced` | Nonlinear candidate with complexity control |
| RBF SVM | `C ∈ {0.1,1,10}`, gamma `scale`/`0.01`/`0.1`, class weight `None`/`balanced` | Alternative nonlinear boundary |
| Gradient Boosting | Estimators `{50,100}`, learning rate `{0.03,0.1}`, depth `{1,2}`, leaf size `{5,10}` | Shallow boosted-tree alternative |

These spaces describe possible values, **not a full Cartesian grid**. Pre-generate at most 12 configurations per non-dummy family per input mode with a fixed search seed. Include calibration choice and raw/engineered features within that same budget. Store the actual candidate list before evaluation. For SVM use `probability=False` with explicit cross-validated sigmoid calibration, rather than layering two probability-calibration mechanisms.

Do not add XGBoost/CatBoost, deep learning, KNN, or ensembles automatically. A small soft-voting extension can be added only as a predeclared later experiment if the core comparisons justify it; it must follow the same nesting. LR must remain eligible throughout. Prefer simpler candidates when accuracy differs by at most 0.01 among feasible candidates, then higher specificity, then higher F2; record a deterministic complexity order in configuration.

Stop at the declared budget. More searches after inspecting outer results are additional exploratory development, not evidence that the original evaluation stayed untouched.

## 8. Evaluation protocol: selection stays inside evaluation

### 8.1 Treatment of the old test set

The historical 61-patient test result is already published in the prototype. Preserve it as a historical comparison, but retire it as a fresh confirmation set. Re-shuffling the same Cleveland patients does not create a genuinely unseen patient cohort.

Use **nested cross-validation on Cleveland** as the primary internal evaluation, with the limitation that this dataset has already informed the prototype. Seek separate-center confirmation under Section 4; do not describe nested CV as new independent clinical validation.

### 8.2 Concrete algorithm

Default: stratified 5-fold outer CV, repeated with two predeclared seeds (`42`, `137`), and stratified 4-fold inner CV. Save all partitions before model fitting. If exact feature-duplicate groups remain, use group-aware stratified partitions and reduce fold counts if class/group counts make the default impossible; record that decision before scoring.

For **each input mode and each outer partition**:

1. Put aside the outer evaluation rows. They cannot influence fitting, parameter choice, calibration, threshold, bands, or feature selection.
2. For each fixed candidate configuration, generate inner OOF positive scores on the outer-training rows. Clone and fit the complete candidate independently in each inner fold.
3. For sigmoid-calibrated candidates, wrap the full preprocessing/classifier pipeline in `CalibratedClassifierCV(method="sigmoid", cv=3)`. Its calibration folds operate only within that inner-training subset. Preprocessing must not be fitted before this wrapper receives the data.
4. Using each candidate's inner OOF scores, select its operating threshold under Section 9. Compare candidates using that same prespecified rule. These OOF scores are **selection evidence** because their labels choose both configuration and threshold.
5. Refit the winning candidate on all outer-training rows, including training-only calibration. Freeze its selected threshold.
6. Predict the outer evaluation rows once. Save their scores, threshold, predicted labels, true labels, mode, fold/repeat identifiers, and selected configuration.

This evaluates the entire selection procedure. Running a grid search once on all Cleveland records and then cross-validating the winning settings would not implement it. [Nested CV rationale](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

After internal evaluation, apply the **same inner selection procedure** to all eligible Cleveland development data and fit the demonstration artifacts. Those final fits do not generate a new training-set accuracy claim. Report nested evaluation as evidence for the procedure, and separately identify the final fitted configuration. Score compatible external cohorts only after freezing it.

### 8.3 Reporting uncertainty and repeat handling

- Report every outer fold and repeat, plus per-repeat pooled held-out metrics. Each patient contributes once per repeat; do not present the repeated predictions as twice as many independent patients.
- Fold mean ± standard deviation describes variability; it is not a confidence interval from independent experiments.
- Use patient/group bootstrap intervals from saved held-out predictions, keeping all repeat records for a patient together. Compute metrics within each repeat and summarize across repeats; do not threshold an averaged score with an unrelated fold threshold.
- State that these intervals condition on the fitted CV runs and do not capture all training/selection uncertainty. For a fixed external model, use patient bootstrap for general metrics and Wilson intervals for sensitivity/specificity proportions.
- Return “not estimable” with counts where a metric needs a missing class or zero denominator; do not hide those cases behind a reassuring zero.
- Do not claim a narrow population guarantee from a small number of positive patients or observed 100% recall.

## 9. Thresholds, recall, and probability quality

### Operating threshold

Use positive class `1` consistently. Consider all distinct inner OOF decision boundaries, including endpoint cases, with prediction rule `score >= threshold`.

1. Keep thresholds with recall ≥ 0.90 and specificity ≥ 0.60.
2. Choose the threshold with highest accuracy; tie-break by higher specificity, then F2, then higher threshold.
3. Compare feasible model configurations using Section 7's rule.
4. If no configuration has a feasible threshold, explicitly mark the target **not met**. For an educational fallback, maximize F2 among thresholds with specificity ≥ 0.60, tie-breaking by accuracy. If none satisfy even that floor, report the failure and suppress categorical risk-band presentation.

Always show the default 0.50 result alongside the selected operating point, and save the full threshold table. The highest threshold achieving the recall target need not maximize accuracy; implement the objective directly. Explain the false-negative/false-positive trade-off using actual counts. [Threshold tuning guidance](https://scikit-learn.org/stable/modules/classification_threshold.html)

### Calibration

Compare uncalibrated and sigmoid-calibrated variants inside selection, except SVM where explicit calibration supplies probability estimates. Assess held-out reliability diagrams, Brier score, and log loss. Avoid isotonic calibration as the initial choice on this small dataset. Calibration data must be separate from each underlying fit. Brier score reflects more than calibration alone. [Probability calibration guidance](https://scikit-learn.org/stable/modules/calibration.html)

Display an “estimated model score” unless the held-out calibration evidence supports stronger probability wording. Even satisfactory calibration within Cleveland does not establish probability validity in a new population. Do not label the score as ten-year risk or diagnostic confidence.

### Low / Medium / High presentation

The trained target remains binary; there are no ground-truth three-class risk labels.

For the first completed release, if bands are shown, use fixed display cutoffs `0.20` and `0.80`, declared here before training. Label them **illustrative model-score bands, not validated clinical risk categories**. They are a presentation convention, not discovered medical thresholds. Keep the binary operating threshold visible and separate; it may fall inside the Medium band.

Report outer-held-out band counts and observed class shares with uncertainty, including empty bands. Do not force a percentage of patients into a band or promise that “Low” rules out disease. If score quality is inadequate, show the numeric score and evaluation limitation without colored risk bands. The old percentile cutoffs `0.182`/`0.858` and their optimized disease shares must not automatically carry over.

## 10. Metrics, error analysis, and overfitting checks

Required report for each mode, candidate family, selected procedure, and compatible external cohort:

- Number of records and class prevalence; exclusions and duplicate-group counts.
- Confusion matrix with explicit `[[TN, FP], [FN, TP]]` order.
- Accuracy, positive recall/sensitivity, specificity, precision, NPV, F1, F2, and balanced accuracy at both thresholds.
- ROC-AUC and **average precision**; do not silently interchange average precision with trapezoidal PR-AUC.
- Brier score, log loss, reliability plot with bin counts, ROC and precision-recall plots, and threshold trade-off plot.
- Per-fold/per-repeat scores, selected hyperparameters, thresholds, and uncertainty.

Compare selected-procedure held-out performance with dummy references. Use the same partitions for fair family and input-mode comparisons. Family-specific outer results may be descriptive; do not pick a new global winner from those outer results and present its score as an unbiased fresh evaluation.

Check training versus validation performance and learning curves using development folds only. Record unusually large gaps, unstable thresholds, and frequent changes in selected model. Investigate false negatives and false positives without editing the dataset to remove difficult legitimate patients. Report descriptive subgroup results by recorded sex and prespecified age groups (`<50`, `50–64`, `≥65`) only with sample/class counts; small subgroups cannot support fairness or safety claims.

A label-shuffling sanity check on the development workflow should remove apparent predictive signal; if it does not, investigate leakage. It is a diagnostic check, not a new performance target. Do not repeat seeds, remove outliers, select features from all labels, or alter the target to make the headline look better.

## 11. Explanations must match the displayed predictor

Refactor `explain.py` around the saved artifact contract:

1. Explain the exact positive-score function used by `predict.py`, including feature engineering and calibration.
2. Use training-only background examples sampled reproducibly. Never use held-out or external patients as explanation background.
3. Use a raw-column model-agnostic permutation explanation for a common implementation across supported models. Its callable rebuilds the named-column DataFrame and invokes the complete pipeline. Cache its background/explainer and cap work for the small app.
4. Specialized tree/linear explanations can be an optimization when they explain the same output. A base-model log-odds explanation must not be labeled as calibrated probability attribution.
5. Test feature alignment, positive-class index, output shape, and the additivity relation in the declared output units. Validate a clear tolerance for approximate explanations.
6. Explain changes in **model score relative to its background**, not biological causation. Correlated inputs and feature masking limit interpretation.
7. On explanation failure, keep the valid prediction but show “explanation unavailable.” Do not substitute an ensemble member's explanation or fabricated prose.

SHAP supports model callables, background maskers, and different output/link units; these must match the chosen implementation. [SHAP Explainer documentation](https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html)

## 12. Streamlit behavior and shared inference

Add `predict.py` as the single interface used by the app and notebook. It validates input, selects the availability-based mode, loads the corresponding artifact, returns the score/decision/threshold, and requests explanations.

Organize the form into clinical details, blood measurements, resting ECG, exercise testing, and specialized tests. Use correct units and category labels. Offer an explicit “unknown/not available” choice where supported; never initialize unavailable specialized tests to normal findings. Keep demonstration examples explicitly labeled and separate from actual user-entered measurements.

The result should include mode used, score, binary operating decision, threshold, optional illustrative band, top contributing inputs, and model/data version. Show a compact model-evaluation panel with actual measured accuracy, recall, specificity, and sample counts. Describe the tool as a college demonstration of disease-presence classification, with the same educational limitation already present in the prototype.

Handle missing/incompatible artifacts, wrong column order, invalid categories, incomplete required exercise inputs, and non-finite values cleanly. Do not log or persist entered patient values by default. Keep everything local in the Streamlit process; a separate API, database, login system, or cloud deployment is unnecessary for this assignment.

## 13. Proposed project structure and artifact contract

Keep the existing flat module layout so the work remains manageable:

```text
heart-risk-classifier/
├── IMPLEMENTATION_PLAN.md
├── README.md
├── requirements.txt
├── requirements-dev.txt
├── requirements-lock.txt
├── config.json                  # seeds, frozen candidates, folds, targets
├── schema.py                    # raw definitions and validation
├── data_prep.py                  # explicit download/cache/load, deterministic cleaning
├── features.py                   # pipeline-compatible deterministic features
├── train.py                      # candidate factories and final fitting
├── evaluate.py                   # nested selection, metrics, intervals, plots
├── predict.py                    # shared raw-input inference and mode routing
├── explain.py
├── app.py
├── data/
│   ├── README.md
│   ├── manifest.json
│   ├── raw/                     # unchanged official source files
│   └── processed/               # deterministic derived data + row/group IDs
├── artifacts/
│   ├── legacy/                  # preserve historical files with provenance status
│   └── <run-id>/
│       ├── full_model.pkl
│       ├── reduced_model.pkl
│       ├── model_metadata.json
│       └── model_metrics.json
├── reports/<run-id>/
│   ├── data_audit.json
│   ├── splits.json
│   ├── candidate_configurations.json
│   ├── experiments.csv
│   ├── outer_predictions.csv
│   ├── external_predictions.csv # only when an eligible cohort is evaluated
│   ├── threshold_tables.csv
│   ├── figures/
│   ├── MODEL_CARD.md
│   └── FINAL_REPORT.md
├── notebooks/01_data_and_model.ipynb
└── tests/
    ├── test_schema.py
    ├── test_pipeline.py
    ├── test_evaluation.py
    ├── test_inference.py
    └── test_explanations.py
```

Each mode's artifact must contain its complete fitted predictor, expected raw columns, positive class, operating threshold, band policy, training-only background, schema version, and mode identifier. Metadata must record data hashes, run/config/code identifiers, Python/library versions, selection status, training cohort, and validation references. Keep values in strict JSON with no NaN/Infinity; use `null` with a reason for unavailable metrics.

Load only project-created trusted pickle files. Inference must check schema and dependency compatibility. Avoid importing `train.py` just to obtain paths; put shared paths in a small common module or derive them locally without creating directories at import time.

## 14. Implementation phases and completion gates

The work estimates below are planning estimates for one student, not commitments about runtime or achievable scores.

| Phase | Work | Completion gate | Estimate |
| --- | --- | --- | --- |
| 1 — Audit and freeze | Preserve legacy artifacts; finalize task, mode definitions, configs, source citations | Historical claims labeled; evaluation policy and candidate budget saved | 0.5–1 day |
| 2 — Data and schema | Acquire/cache official data; hashes, validation, duplicate/missingness audit | Reproducible offline loading; invalid labels fail; provenance complete | 1 day |
| 3 — Reliable pipelines | Fold-local transforms, raw-input predictors, dummy/LR baseline, both modes | Training/inference parity and leakage tests pass | 1–1.5 days |
| 4 — Selection and evaluation | Bounded candidates, nested CV, threshold policy, calibration, all metrics | Saved outer predictions reproduce reported metrics; no outer tuning | 2–3 days |
| 5 — Final fit and external check | Fit frozen artifacts; evaluate compatible separate centers | External eligibility/results documented, including poor or unavailable results | 0.5–1 day |
| 6 — App and explanations | Correct form, shared inference, exact-predictor SHAP | Both modes work; unknown specialized values never become normal constants | 1–2 days |
| 7 — Submission | Notebook, report, model card, README, clean-environment verification | Another student can reproduce and demonstrate the project from instructions | 1 day |

Dependencies: phases 1–3 precede trustworthy experiments; phase 4 precedes final score claims; external scoring follows model freeze; UI and explanation work can use development artifacts but must be checked against final ones. Prioritize evaluation correctness over adding more algorithms or visual polish.

## 15. Meaningful tests and reproducibility checks

Use `pytest` for the important correctness boundaries, not for duplicating every implementation detail:

- **Data contract:** original 0–4 mapping, rejected missing/bad targets, rejected category remappings, preserved explicit unknowns, duplicate groups isolated across folds, reproducible raw hashes.
- **Leakage regression:** changing only outer-evaluation values must not change fitted imputation statistics, selected configuration, calibration, or threshold for that split. Source-code inspection alone is insufficient.
- **Selection:** a hand-constructed score/label example verifies the recall/specificity constraints and accuracy objective, tie handling, endpoint thresholds, and infeasible-target fallback. Always-positive must fail the specificity floor when negatives exist.
- **Metrics:** confusion-matrix totals and metric values match saved predictions; single-class cases are explicitly marked; repeated patients are not counted as independent for intervals.
- **Inference:** prediction survives save/load unchanged; reordered raw columns are handled by name; wrong schema/version fails clearly; availability routing chooses the expected artifact.
- **Explanation:** class and feature alignment, deterministic background selection, additivity tolerance, calibrated-output matching, and failure behavior.
- **End to end:** small real-data smoke run, full frozen evaluation, app exercise in both modes, and clean notebook execution from documented directories.

Choose a supported Python version and resolve the existing dependencies together in a clean virtual environment. Pin the versions that actually pass these checks; do not invent a working version combination in advance. Add `pytest`, notebook execution support, and other development-only tools separately. Record the environment and deterministic seeds; restrict parallelism to one search level to avoid excessive CPU/memory use.

Proposed commands **to implement and document later**; these CLI flags do not exist yet:

```bash
cd heart-risk-classifier
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
python data_prep.py --download --source uci-original
python data_prep.py --audit
python evaluate.py --config config.json --nested-cv
python train.py --config config.json --fit-final
python evaluate.py --external --run-id <run-id>
python -m pytest
streamlit run app.py
```

The final report must contain the exact real commands and environment used, not merely these proposed interfaces.

## 16. Literature review and college deliverables

One important verified reference issue: the Scientific Reports paper linked in `../References_Related_Heart_Disease.md`, “Comparative analysis of heart disease prediction using logistic regression, SVM, KNN, and random forest with cross-validation for improved accuracy,” is currently marked **RETRACTED ARTICLE** by its publisher. The page states a retraction date of 20 April 2026. Do not use its performance claims to justify model selection or an accuracy target. [Publisher article page](https://www.nature.com/articles/s41598-025-93675-1)

Other supplied references have not all been independently verified in this planning pass. Before including them in the submission, obtain the original paper, verify title/authors/DOI/publication status, inspect its dataset and split strategy, and separate tabular disease classification from ECG-waveform or longitudinal prediction. Consensus links are discovery aids, not substitutes for a checked primary citation. Do not transfer reported accuracy across different tasks or datasets.

The submission should include:

1. **README:** accurate task definition, data source, setup/train/app commands, input meanings, actual results, and limitations. Replace prototype claims only after reproducing new results.
2. **Executed notebook:** data audit, training-only exploratory analysis, shared pipeline calls, honest evaluation plots, and consistent example explanations. Avoid maintaining a second training implementation.
3. **Final report:** abstract, problem statement, verified related work, source data and exclusions, methodology, leakage prevention, results with uncertainty, error analysis, input-mode comparison, external findings, limitations, and future work.
4. **Model card:** intended educational use, target/cohort, input requirements, missingness rules, operating policy, calibration evidence, subgroup limitations, and reproducibility identifiers.
5. **Demo materials:** a short presentation and reproducible example inputs showing both correct and incorrect classifications from held-out predictions, without presenting hand-picked examples as performance evidence.

### Final definition of done

- [ ] Real data and original label coding are traceable and reproducible offline.
- [ ] Medical-input labels and prediction scope are correct throughout.
- [ ] All learned preprocessing, tuning, calibration, and threshold selection stay inside training partitions.
- [ ] LR can win; every candidate has the same evaluation rules and a bounded search budget.
- [ ] Both full and reduced input modes have independent artifacts and evaluation evidence.
- [ ] Recall, specificity, accuracy, precision, uncertainty, and error counts are reported together.
- [ ] The 90% accuracy aspiration is explicitly met or not met using observed held-out evidence.
- [ ] Stored predictions reproduce every headline result; no numerical results are fabricated.
- [ ] External evaluation is reported honestly, or incompatibility is documented.
- [ ] App, explanations, saved predictor, and notebook use the same inference contract.
- [ ] Tests pass and the documented workflow works in a clean environment.
- [ ] References are checked, the retracted paper is excluded as supporting evidence, and the college report is complete.

An accurately evaluated model below 90% accuracy can satisfy this plan. A higher number obtained through leakage, repeated test-set tuning, unverifiable data, or selective reporting cannot.
