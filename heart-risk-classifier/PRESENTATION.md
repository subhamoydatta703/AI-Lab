# Heart Risk Classifier — presentation outline

## Slide 1 — Problem and scope

- College project: classify recorded coronary disease presence using machine learning.
- Real, original UCI Heart Disease records; no synthetic patient expansion.
- Local Streamlit application with per-prediction SHAP explanations.
- Educational use; neither diagnosis nor future heart-attack risk prediction.

## Slide 2 — Data and inputs

- Cleveland: 303 patients, 139 positive and 164 negative; 13 predictors.
- Original target 0 → absent; 1–4 → present.
- Clinical, blood, resting ECG, and exercise-test measurements.
- Full mode uses fluoroscopy and thallium results; reduced mode excludes both.
- Missing specialized reports never become normal findings.

## Slide 3 — Reliable pipeline

- Validate original codes and reject malformed labels.
- Impute, transform, optionally engineer, and fit only inside training folds.
- Compare regularized Logistic Regression, Random Forest, calibrated SVM, and Gradient Boosting.
- Freeze at most 12 configurations per family; no unbounded search or split shopping.

## Slide 4 — Evaluation method

- Two repeats of 5-fold outer CV, with 4-fold inner selection.
- Configuration, calibration, features, and threshold selected inside training.
- Inner goals: recall ≥90%, specificity ≥60%, then accuracy with a small simplicity tolerance.
- Outer predictions estimate the complete selection procedure.
- Report precision, specificity, confusion counts, AUC, calibration, and uncertainty together.

## Slide 5 — Honest internal results

| Mode / policy | Accuracy | Recall | Specificity |
| --- | ---: | ---: | ---: |
| Full, recall-focused | 78.2% | 88.1% | 69.8% |
| Full, threshold 0.50 | 85.5% | 81.3% | 89.0% |
| Reduced, recall-focused | 74.1% | 87.4% | 62.8% |

- Neither accuracy above 90% nor held-out recall of 90% was achieved.
- Higher recall produces more false positives; show `reports/uci-nested-v1/figures/full_evaluation.png`.
- Same 303 patients across repeats; no inflated independent sample count.

## Slide 6 — Generalization and limitations

- Most external records lack required tests; exclusions cause selection bias.
- Reduced Hungarian subset: 95 eligible, 97.1% recall, 29.6% specificity.
- Reduced VA subset: 64 eligible, 100% recall, 10.0% specificity.
- Full-mode external evidence is only one eligible patient per center: insufficient.
- Switzerland cholesterol is zero throughout: unsupported, not invented or imputed wholesale.
- Historical, small clinical cohorts do not establish clinical suitability.

## Slide 7 — Demonstration

1. Activate `.venv` and run `streamlit run app.py`.
2. Select a labeled public-dataset example and classify it.
3. Explain score, operating threshold, and SHAP contributions.
4. Use a reduced-mode example to show separate-model routing.
5. Show held-out false-positive and false-negative examples in the notebook/report. Their names describe outer-CV outcomes; final refits may differ.

## Slide 8 — Reproducibility and future work

- Original source bytes, hashes, frozen partitions/candidates, per-patient predictions, trained artifacts, and locked environment are included.
- Automated tests check leakage boundaries, inputs, inference, SHAP, saved results, and both app modes.
- Executed notebook, final report, model card, and data attribution accompany the application.
- Next research step: representative prospective data and independent validation, rather than adding searches until a desired number appears.
- The retracted comparison paper from the initial references was excluded as supporting evidence.
