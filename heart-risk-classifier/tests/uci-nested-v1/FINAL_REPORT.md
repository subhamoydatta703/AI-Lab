# Heart Risk Classifier — final experiment report

Run: `uci-nested-v1`. Generated from stored predictions and metrics; no manually substituted scores.

## Abstract

A local educational application classifies recorded coronary disease presence from the original UCI Cleveland data. Two input modes are evaluated using a fixed search budget, training-only preprocessing and calibration, and repeated nested cross-validation. Separate UCI centers are evaluated only on compatible complete-input subsets. The application explains the exact fitted score with SHAP. This is not future-event risk prediction or clinical validation.

## Data and methodology

The primary dataset contains 303 records (139 positive, 164 negative), 13 predictors, and six missing feature cells. Labels 1–4 are mapped to positive; label 0 to negative. The full mode uses 13 predictors; reduced mode excludes fluoroscopy (`ca`) and thallium (`thal`). Source bytes and SHA-256 hashes are preserved under `data/`. The primary dataset has no exact feature duplicates in either mode.

Two predeclared 5-fold outer runs use seeds 42 and 137. Each outer-training partition evaluates a frozen list of up to 12 configurations per family through 4-fold inner OOF predictions. All imputers, transforms, engineering, and 3-fold sigmoid calibration are fitted inside the appropriate training partitions. The families are Logistic Regression, Random Forest, RBF SVM, and Gradient Boosting.

Inner selection maximizes accuracy subject to recall ≥0.90 and specificity ≥0.60, allowing the predeclared 0.01 accuracy tolerance for simpler models. If no configuration is feasible, the recorded fallback maximizes F2 subject to the specificity floor. Outer labels never set thresholds or select configurations. Default-threshold results are also retained. The historical prototype already used Cleveland, so this is internal evaluation of a revised procedure, not an independent new clinical study.

## Internal held-out results

| Mode | Accuracy | Recall | Specificity | Precision | F1 | F2 | ROC-AUC | AP | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 78.2% | 88.1% | 69.8% | 71.3% | 78.8% | 84.1% | 0.907 | 0.906 | 0.118 |
| reduced | 74.1% | 87.4% | 62.8% | 66.6% | 75.6% | 82.3% | 0.859 | 0.845 | 0.152 |

Values above are the mean of per-repeat pooled metrics. Each repeat evaluates each of the same 303 patients once; 606 repeated predictions are not 606 independent patients.

### Full mode

Accuracy above 90%: **not met**. Outer mean recall ≥90%: **not met**. Inner selection target misses: 0.

| Metric | Conditional cluster-bootstrap 95% interval |
| --- | --- |

| accuracy | 73.8%–82.7% |

| recall | 82.3%–93.1% |

| specificity | 63.3%–76.6% |

| precision | 64.6%–77.8% |

| roc_auc | 87.2%–94.0% |


These intervals preserve patient groups across repeats and condition on the fitted runs; they do not capture all model-selection or training uncertainty. Fold standard deviations are descriptive, not confidence intervals.

| Repeat | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |

| 1 | 111 | 53 | 16 | 123 |

| 2 | 118 | 46 | 17 | 122 |


At 0.50: accuracy 85.5%, recall 81.3%, specificity 89.0%.


![full evaluation](figures/full_evaluation.png)


Family comparisons below are descriptive fold means and did not replace the nested selection rule.

| Family | Accuracy | Recall | Specificity | Brier |
| --- | ---: | ---: | ---: | ---: |

| logistic | 78.9% | 89.6% | 69.9% | 0.115 |

| svm | 77.4% | 88.9% | 67.7% | 0.129 |

| forest | 77.9% | 88.5% | 68.9% | 0.126 |

| boosting | 77.5% | 87.4% | 69.3% | 0.124 |


Dummy references (default threshold):

| Strategy | Accuracy | Recall | Specificity |
| --- | ---: | ---: | ---: |

| most_frequent | 54.1% | 0.0% | 100.0% |

| stratified | 48.5% | 45.3% | 51.2% |

| constant | 45.9% | 100.0% | 0.0% |

### Reduced mode

Accuracy above 90%: **not met**. Outer mean recall ≥90%: **not met**. Inner selection target misses: 0.

| Metric | Conditional cluster-bootstrap 95% interval |
| --- | --- |

| accuracy | 69.1%–78.4% |

| recall | 81.5%–92.2% |

| specificity | 55.7%–69.5% |

| precision | 59.7%–72.8% |

| roc_auc | 81.8%–89.7% |


These intervals preserve patient groups across repeats and condition on the fitted runs; they do not capture all model-selection or training uncertainty. Fold standard deviations are descriptive, not confidence intervals.

| Repeat | TN | FP | FN | TP |
| --- | ---: | ---: | ---: | ---: |

| 1 | 103 | 61 | 14 | 125 |

| 2 | 103 | 61 | 21 | 118 |


At 0.50: accuracy 77.4%, recall 74.8%, specificity 79.6%.


![reduced evaluation](figures/reduced_evaluation.png)


Family comparisons below are descriptive fold means and did not replace the nested selection rule.

| Family | Accuracy | Recall | Specificity | Brier |
| --- | ---: | ---: | ---: | ---: |

| logistic | 74.4% | 88.1% | 62.8% | 0.143 |

| svm | 72.9% | 86.0% | 61.9% | 0.159 |

| forest | 73.4% | 87.1% | 62.0% | 0.155 |

| boosting | 76.1% | 89.2% | 65.0% | 0.148 |


Dummy references (default threshold):

| Strategy | Accuracy | Recall | Specificity |
| --- | ---: | ---: | ---: |

| most_frequent | 54.1% | 0.0% | 100.0% |

| stratified | 48.5% | 45.3% | 51.2% |

| constant | 45.9% | 100.0% | 0.0% |


## Separate-center results

The model files and thresholds were frozen before external performance scoring. Only complete, supported measurements were eligible. Missing measurements, nonpositive pressure/cholesterol/heart rate, unsupported values, and exact development overlaps were excluded and counted. Reason counts may overlap. This conservative policy can introduce selection bias and does not validate performance on excluded patients.

| Mode | Center | Eligible / source | Accuracy | Recall | Specificity |
| --- | --- | ---: | ---: | ---: | ---: |

| full | hungarian | 1/294 | 100.0% | 100.0% | not estimable |

| full | switzerland | 0/123 | not estimable | not estimable | not estimable |

| full | va | 1/200 | 100.0% | 100.0% | not estimable |

| reduced | hungarian | 95/294 | 77.9% | 97.1% | 29.6% |

| reduced | switzerland | 0/123 | not estimable | not estimable | not estimable |

| reduced | va | 64/200 | 85.9% | 100.0% | 10.0% |


External confidence intervals, denominators, and exclusion reasons are in `external_metrics.json`. Small or single-class eligible cohorts cannot establish robust generalization. Switzerland has zero recorded cholesterol in every row and is incompatible with these input requirements; these are not treated as measured cholesterol values.


## Final fitted demonstration models

These are refitted on all Cleveland development records after the nested evaluation. Their inner selection figures are development evidence, not new held-out performance.

| Mode | Configuration | Threshold | Selection status |
| --- | --- | ---: | --- |

| full | logistic-12 | 0.2409 | feasible |

| reduced | logistic-04 | 0.3220 | feasible |


## Overfitting, calibration, and error analysis

Training/outer gaps, all hyperparameter selections, and threshold variation are preserved in fold records. Reliability plots and five-bin calibration counts show probability quality; a lower Brier score alone does not establish calibration. SHAP describes model associations rather than medical causation. Score bands remain disabled; illustrative 0.20/0.80 band summaries are exploratory and are not clinical categories.


Full label-shuffle diagnostic: held-out accuracy 59.0%, ROC-AUC 0.607. This single shuffled run is a leakage sanity check, not a formal permutation significance test.


![full learning curves](figures/full_learning_curve.png)


Reduced label-shuffle diagnostic: held-out accuracy 59.0%, ROC-AUC 0.604. This single shuffled run is a leakage sanity check, not a formal permutation significance test.


![reduced learning curves](figures/reduced_learning_curve.png)


Subgroup results by recorded sex and prespecified age groups are in `internal_metrics.json`, with repeat-specific class counts. Small groups and broad uncertainty preclude fairness or safety claims. False positives and negatives remain in the report; legitimate difficult records were not removed to improve scores.

## Limitations and future work

Small historical referral cohorts, missing specialized tests, selection bias in complete-case external subsets, and absent patient identifiers limit interpretation. Exact feature grouping cannot rule out every repeated individual. More representative prospective data and independent validation are needed before any clinical use. Further algorithm searches after seeing these results would be new exploratory work and need new confirmation data. No accuracy ceiling or guaranteed 90% performance is claimed.

## Reproduction

From the project folder, install Python 3.12 and `requirements-lock.txt`, then run:

```bash
python data_prep.py --audit
python -m pytest -q
python evaluate.py --nested-cv
python train.py --fit-final
python evaluate.py --external
python evaluate.py --diagnostics
python evaluate.py --report
streamlit run app.py
```

The included run resumes completed folds and preserves final/external artifacts. For a fresh reproduction, copy `config.json`, change only its `run_id`, and pass that config to every training/evaluation command. Protocol, exact environment, code hashes, data hashes, partitions, candidates, thresholds, and patient predictions are saved.

## Verified supporting references

- [UCI Heart Disease and original variable definitions](https://archive.ics.uci.edu/dataset/45/heart+disease). Dataset attribution is in `data/README.md`.

- [scikit-learn leakage guidance](https://scikit-learn.org/stable/common_pitfalls.html).

- [Nested versus non-nested CV](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).

- [Decision-threshold tuning](https://scikit-learn.org/stable/modules/classification_threshold.html).

- [Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).

- [SHAP model-callable interface](https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html).

The supplied Scientific Reports comparison is marked [retracted by the publisher](https://www.nature.com/articles/s41598-025-93675-1), and was excluded as supporting evidence. Other supplied domain papers were not used to assert performance because their full methods and publication status have not all been verified.
