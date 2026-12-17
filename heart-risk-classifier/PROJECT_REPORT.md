# Heart Risk Classifier Using Machine Learning

## Project Report

**Author:** Subhamoy Datta  
**Project:** Heart Risk Classifier  
**Report date:** 13 November 2026  
**Experiment run:** `uci-nested-v1`  
**Implementation:** Python, scikit-learn, Streamlit, and SHAP

---

## Abstract

This project implements a reproducible machine learning application for classifying recorded coronary heart disease presence using the original UCI Heart Disease dataset. The system accepts structured clinical, blood, resting ECG, exercise-test, and specialized-test measurements. It provides an estimated model score, a binary classification at a documented operating threshold, and SHAP explanations of the same saved prediction function.

The primary development dataset consists of 303 Cleveland records. Logistic Regression, Random Forest, RBF Support Vector Machine, and Gradient Boosting were compared through a fixed search budget and repeated nested cross-validation. Data imputation, model selection, feature engineering, calibration, and threshold selection were confined to the appropriate training partitions. Two separately evaluated input modes support patients with and without the specialized fluoroscopy and thallium measurements.

The full-mode evaluation achieved 78.2% accuracy, 88.1% recall, and 69.8% specificity at recall-focused operating points. At a default threshold of 0.50, the same evaluation procedure achieved 85.5% accuracy and 81.3% recall. Accuracy above 90% and held-out recall of 90% were not achieved. External complete-input subsets revealed poor specificity and substantial eligibility limitations. These findings are reported without changing the original targets or hiding unfavorable results.

The completed deliverables include a local Streamlit application, trained models, an executed notebook, automated tests, original data files and hashes, saved experiment records, and project documentation. The system is an educational disease-presence classifier, not a diagnostic tool or a predictor of future heart attacks.

## 1. Introduction and problem statement

The project investigates how structured patient measurements can support a binary machine learning classification task while remaining understandable and reproducible. Its emphasis is both predictive performance and experimental correctness: an attractive accuracy number is insufficient if preprocessing leaks evaluation data or if the test set repeatedly guides model selection.

The initial prototype already included training scripts, a Streamlit form, SHAP code, and stored results. Review identified full-data imputation before splitting, restricted final model selection, inaccurate labels for specialized tests, and an explanation input-representation problem. The completed implementation replaces those paths with shared schema validation, fold-local pipelines, nested evaluation, and a single raw-input inference interface.

The prediction target is the presence label recorded in the UCI dataset. It does not represent a future cardiac event, disease progression, or ten-year cardiovascular risk. The name “Heart Risk Classifier” is retained as the project title; the application and documentation state the narrower prediction scope.

## 2. Objectives and project scope

The objectives were to:

1. Use real, traceable data with original feature and target definitions.
2. Compare multiple suitable machine learning families using the same evaluation rules.
3. Improve the accuracy–recall balance without leaking evaluation information or searching indefinitely.
4. Support missing specialized reports through a separately trained reduced-input model.
5. Explain the exact displayed model score with SHAP.
6. Provide a usable local interface and reproducible submission materials.
7. Report uncertainty, false positives, false negatives, and external limitations honestly.

The development selection target was recall of at least 0.90 with specificity of at least 0.60. Among feasible choices, accuracy was maximized with a predeclared 0.01 tolerance for simpler models. These are experimental project choices, not medically validated operating requirements. Accuracy above 90% was an aspiration, not a guaranteed result.

The scope excludes scan reading, OCR, ECG waveform classification, echocardiogram image analysis, clinical diagnosis, treatment recommendations, and cloud deployment. No separate backend or database is required.

## 3. Dataset description and provenance

### 3.1 Source and cohort roles

The source is the original [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X). The official archive and its processed cohort files are cached unchanged under `data/raw/`.

| Cohort | Original records | Role in this project |
| --- | --- | --- |
| Cleveland | 303 | Development, nested internal evaluation, and final model fitting |
| Hungarian | 294 | Separate external evaluation subject to eligibility |
| Switzerland | 123 | Audited; incompatible with supported cholesterol input requirements |
| VA Long Beach | 200 | Separate external evaluation subject to eligibility |

The four original processed files contain 920 records in total before validation or exclusions. They were not pooled and randomly split as a substitute for external evaluation. Only Cleveland was used for model development. No Kaggle repackaging, synthetic patient expansion, or oversampling was used.

`data/manifest.json` records the acquisition URL, retrieval time, parsing rules, target mapping, and SHA-256 hashes. Training verifies those hashes and uses the cached snapshot offline. `data/data_audit.json` records observed cohort counts, missingness, category problems, and unsupported numerical values.

### 3.2 Target and class distribution

The original target `num` is mapped as follows:

- `num = 0`: disease-absent class, encoded as 0.
- `num ∈ {1, 2, 3, 4}`: disease-present class, encoded as 1.

Cleveland contains **164 negative and 139 positive records**. Missing or invalid labels are rejected before conversion; they cannot silently become negative cases. Cleveland has six missing feature cells: four in `ca` and two in `thal`. No exact feature-duplicate rows were found in either supported Cleveland input mode.

### 3.3 Feature definitions

| Feature | Meaning and original representation |
| --- | --- |
| `age` | Age in years |
| `sex` | Recorded category: 0 female, 1 male |
| `cp` | Chest pain: 1 typical angina, 2 atypical angina, 3 non-anginal pain, 4 asymptomatic |
| `trestbps` | Resting blood pressure, mmHg |
| `chol` | Total serum cholesterol, mg/dL |
| `fbs` | Fasting blood sugar greater than 120 mg/dL: 0/1 |
| `restecg` | 0 normal, 1 ST-T abnormality, 2 probable/definite left ventricular hypertrophy |
| `thalach` | Maximum achieved heart rate during exercise, bpm |
| `exang` | Exercise-induced angina: 0/1 |
| `oldpeak` | Exercise ST depression relative to rest, original UCI scale |
| `slope` | Peak-exercise ST slope: 1 upsloping, 2 flat, 3 downsloping |
| `ca` | Number of major vessels colored by fluoroscopy, 0–3 |
| `thal` | Thallium stress-test result: 3 normal, 6 fixed defect, 7 reversible defect |

The specialized fields are not echocardiography measurements, and `thal` does not mean a thalassemia blood-test result. The application avoids assuming an undocumented unit for `oldpeak` and labels it using the original UCI scale. Category meanings are centralized in `schema.py`.

### 3.4 Input modes

**Full mode** uses all 13 raw predictors. **Reduced mode** uses the remaining 11 predictors when either `ca` or `thal` is unavailable. Reduced mode still requires exercise-test measurements; it is not a blood-report-only model.

Mode selection depends only on measurement availability. The system never chooses whichever model produces the preferred output. Missing specialized values are not replaced with normal constants. Each mode has its own fitted predictor, threshold, artifact metadata, and evaluation evidence.

## 4. Methodology

### 4.1 Data validation and preprocessing

The loader preserves original source bytes and treats `?` as a missing measurement. Input validation rejects malformed values, infinity, unsupported category codes, and unsupported zero or negative measurements. Invalid values are distinguished from explicitly missing values.

Continuous values are median-imputed and categorical values are most-frequent-imputed within each training fold. Numeric scaling is applied where useful for Logistic Regression and SVM; categorical fields are one-hot encoded using original UCI domains. An entirely missing training predictor triggers an explicit compatibility error rather than silent column removal.

All learned transformations belong to the complete estimator. Evaluation rows pass through frozen transforms learned from their corresponding training partition. App and notebook predictions use this same raw-input pipeline.

### 4.2 Experimental feature engineering

A small optional feature set was compared with raw-only inputs inside selection:

| Engineered feature | Definition |
| --- | --- |
| `hr_fraction` | `thalach / max(220 - age, 1)` |
| `oldpeak_per_100hr` | `oldpeak × 100 / max(thalach, 1)` |
| `n_risk_factors` | Count of the predefined conditions `fbs ≥ 1`, `chol ≥ 240`, `trestbps > 140`, `exang = 1`, and `oldpeak > 0` |

These are experimental interactions, not validated clinical scores. Their inclusion was a model-selection choice rather than an assumption that they must improve prediction. The final full model retained them; the final reduced model used raw inputs only.

### 4.3 Model families

| Model | Role and controlled choices |
| --- | --- |
| Logistic Regression | Regularized linear model; C and class weighting |
| Random Forest | Nonlinear tree ensemble; depth, leaf size, feature sampling, and class weighting |
| RBF SVM | Nonlinear decision boundary; C, gamma, class weighting, and explicit sigmoid calibration |
| Gradient Boosting | Sequential shallow-tree ensemble; learning rate, tree count, depth, and leaf size |
| Dummy references | Most-frequent, stratified, and always-positive comparisons |

There were **48 frozen configurations per input mode**, with 12 per non-dummy family. Feature and calibration choices counted within that budget. Random Forest was not automatically selected over Logistic Regression. Every eligible family could win under the same policy. No deep learning or additional frameworks were added merely to increase the algorithm count.

### 4.4 Nested cross-validation

The internal evaluation used two predeclared seeds, 42 and 137, with five outer folds in each repeat. For each outer-training partition, four inner folds generated out-of-fold scores for every fixed candidate. These inner scores selected the model configuration and operating threshold.

Optional sigmoid calibration used three folds confined to the relevant training subset, wrapping the entire preprocessing and classification pipeline. Group-aware splitting keeps exact observed feature groups together when duplicates exist.

After inner selection, the chosen configuration was refitted on the outer-training partition and evaluated on its untouched outer fold. Outer labels did not choose features, hyperparameters, calibration, thresholds, or score bands. Final demonstration models were selected and refitted on all Cleveland development data only after the internal procedure was evaluated.

Each repeat yields one held-out prediction per patient. The 606 prediction records per mode represent repeated evaluation of **303 patients**, not 606 independent patients. The historical prototype already used Cleveland; consequently, this is revised internal evaluation, not an entirely new independent validation study.

### 4.5 Operating-threshold policy

A positive decision is made when the model score is greater than or equal to the threshold. All distinct inner out-of-fold score boundaries, including endpoint cases, were considered.

The procedure first requires recall ≥0.90 and specificity ≥0.60, then maximizes accuracy. Among similarly accurate feasible candidates, the predeclared simplicity preference applies. If no candidate meets both constraints, the recorded fallback prioritizes F2 while maintaining the specificity floor where possible. The policy was not changed after viewing outer-fold results.

Default-threshold results at 0.50 are also reported so the accuracy–recall trade-off remains visible. The final fitted thresholds are not presented as clinically validated decision rules.

### 4.6 Metrics and uncertainty

Let TP and TN denote correctly predicted positive and negative cases; FP and FN denote false positives and false negatives.

| Metric | Definition or interpretation |
| --- | --- |
| Accuracy | `(TP + TN) / (TP + TN + FP + FN)` |
| Recall / sensitivity | `TP / (TP + FN)` |
| Specificity | `TN / (TN + FP)` |
| Precision | `TP / (TP + FP)` |
| F1 | `2TP / (2TP + FP + FN)` |
| F2 | `5TP / (5TP + 4FN + FP)`; emphasizes recall more than F1 |
| Balanced accuracy | Mean of recall and specificity |
| ROC-AUC | Ranking performance across operating thresholds |
| Average precision (AP) | Precision–recall summary; not silently substituted for trapezoidal PR-AUC |
| Brier score and log loss | Quality of probability-scale predictions; lower values are preferable |

Conditional 95% bootstrap intervals preserve patient groups across repeats. They condition on these fitted runs and do not include every source of training or selection uncertainty. Fold standard deviations describe variation; they are not confidence intervals from independent experiments. Metrics with unavailable denominators are explicitly marked as not estimable.

## 5. Internal evaluation results

### 5.1 Recall-focused operating points

The following values are means of the per-repeat pooled held-out metrics for the complete selection procedure.

| Mode | Accuracy | Recall | Specificity | Precision | F1 | F2 | ROC-AUC | AP | Brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Full | 78.2% | 88.1% | 69.8% | 71.3% | 78.8% | 84.1% | 0.907 | 0.906 | 0.118 |
| Reduced | 74.1% | 87.4% | 62.8% | 66.6% | 75.6% | 82.3% | 0.859 | 0.845 | 0.152 |

**Accuracy above 90% was not achieved. Outer mean recall of 90% was not achieved either.** The development selection constraint does not guarantee the same recall on unseen records. All outer results, including target misses, were retained.

### 5.2 Default threshold comparison

These values apply threshold 0.50 to the same selected-procedure outer scores; they are not a separate model selected using outer accuracy.

| Mode | Accuracy | Recall | Specificity | Precision |
| --- | --- | --- | --- | --- |
| Full | 85.5% | 81.3% | 89.0% | 86.3% |
| Reduced | 77.4% | 74.8% | 79.6% | 75.6% |

Full-mode accuracy is higher at the default threshold, but recall is lower. The recall-focused operating points catch more positive cases while also flagging more negative cases. This trade-off is reported rather than describing one metric as a universal improvement.

### 5.3 Confusion matrices

Counts below follow the explicit matrix ordering `[[TN, FP], [FN, TP]]`. Each row covers 303 held-out records in one repeat.

| Mode | Repeat | TN | FP | FN | TP |
| --- | --- | --- | --- | --- | --- |
| Full | 1 | 111 | 53 | 16 | 123 |
| Full | 2 | 118 | 46 | 17 | 122 |
| Reduced | 1 | 103 | 61 | 14 | 125 |
| Reduced | 2 | 103 | 61 | 21 | 118 |

For example, the first full-mode repeat caught 123 positive cases and missed 16, while incorrectly flagging 53 negative cases. These errors are retained in the saved prediction files.

### 5.4 Conditional 95% intervals

| Mode | Accuracy interval | Recall interval | Specificity interval |
| --- | --- | --- | --- |
| Full | 73.8%–82.7% | 82.3%–93.1% | 63.3%–76.6% |
| Reduced | 69.1%–78.4% | 81.5%–92.2% | 55.7%–69.5% |

The intervals are broad enough to matter. An observed point estimate cannot be interpreted as a guaranteed population performance level.

### 5.5 Descriptive family comparison

These are outer **fold means for family-specific inner selection**, rather than the per-repeat pooled metrics of the overall selection procedure. They did not replace the declared selection policy or provide a fresh test set for choosing a global winner.

| Mode | Family | Accuracy | Recall | Specificity | Brier |
| --- | --- | --- | --- | --- | --- |
| Full | logistic | 78.9% | 89.6% | 69.9% | 0.115 |
| Full | svm | 77.4% | 88.9% | 67.7% | 0.129 |
| Full | forest | 77.9% | 88.5% | 68.9% | 0.126 |
| Full | boosting | 77.5% | 87.4% | 69.3% | 0.124 |
| Reduced | logistic | 74.4% | 88.1% | 62.8% | 0.143 |
| Reduced | svm | 72.9% | 86.0% | 61.9% | 0.159 |
| Reduced | forest | 73.4% | 87.1% | 62.0% | 0.155 |
| Reduced | boosting | 76.1% | 89.2% | 65.0% | 0.148 |

A family may have a higher descriptive outer mean without becoming the final artifact. The final artifact is selected from training-only inner evidence; selecting it again from outer performance would reuse evaluation information.

### 5.6 Evaluation figures

![Full-mode held-out evaluation](reports/uci-nested-v1/figures/full_evaluation.png)

*Figure 1. Full-mode first-repeat outer predictions: ROC, precision–recall, reliability, confusion matrix, descriptive threshold trade-off, and score distribution.*

![Reduced-mode held-out evaluation](reports/uci-nested-v1/figures/reduced_evaluation.png)

*Figure 2. Equivalent evaluation views for reduced mode. Trade-off curves are descriptive and were not used to retune the completed experiment.*

## 6. External-center evaluation

Final artifact hashes and thresholds were frozen before external performance scoring. Eligibility required complete supported inputs for the selected mode, valid labels and categories, and no exact feature overlap with development. Within-center exact feature duplicates receive one evaluation vote. Exclusion reason counts are preserved and may overlap.

Nonpositive blood pressure, cholesterol, and achieved heart rate were not treated as supported measurements. Negative ST-depression values fall outside the implemented Cleveland schema and were excluded rather than clipped. These conservative eligibility rules substantially limit the external samples and can introduce selection bias.

| Mode | Cohort | Eligible / source | Accuracy | Recall | Specificity |
| --- | --- | --- | --- | --- | --- |
| Full | hungarian | 1/294 | 100.0% | 100.0% | Not estimable |
| Full | switzerland | 0/123 | Not estimable | Not estimable | Not estimable |
| Full | va | 1/200 | 100.0% | 100.0% | Not estimable |
| Reduced | hungarian | 95/294 | 77.9% | 97.1% | 29.6% |
| Reduced | switzerland | 0/123 | Not estimable | Not estimable | Not estimable |
| Reduced | va | 64/200 | 85.9% | 100.0% | 10.0% |

Only one record each from Hungarian and VA qualifies for full mode. Their individual correct predictions do **not** establish 100% generalization performance. Specificity cannot be estimated because those eligible samples contain no negative cases.

For reduced mode, the Hungarian subset contains 68 positive and 27 negative cases; its confusion matrix is `[[8, 19], [2, 66]]`. The VA subset contains 54 positive and 10 negative cases; its matrix is `[[1, 9], [0, 54]]`. High recall accompanies poor specificity, particularly in VA. These findings demonstrate a generalization limitation rather than evidence of clinical suitability.

Switzerland records zero cholesterol in every row, so neither implemented mode has eligible records under the declared input requirements. Entire missing reports were not replaced with invented normal values. External Wilson and bootstrap intervals, denominators, and all exclusions are available in `reports/uci-nested-v1/external_metrics.json`.

## 7. Final selected models

Both final demonstration artifacts are Logistic Regression pipelines fitted on all 303 Cleveland records after training-only selection. These refits do not create additional held-out accuracy evidence.

| Setting | Full model | Reduced model |
| --- | --- | --- |
| Configuration ID | logistic-12 | logistic-04 |
| Raw input count | 13 | 11 |
| Regularization C | 1.0 | 0.1 |
| Class weight | None | Balanced |
| Engineered interactions | Included | Not included |
| Additional sigmoid calibration | Not selected | Not selected |
| Operating threshold | 0.2409 | 0.3220 |
| Stored artifact | `artifacts/uci-nested-v1/full_model.pkl` | `artifacts/uci-nested-v1/reduced_model.pkl` |

Calibration variants were evaluated; their consideration does not mean that both final models are calibrated wrappers. The interface therefore uses “estimated model score” and does not label the number as diagnostic confidence or future-event probability.

## 8. Explainability with SHAP

The explanation layer uses permutation SHAP on the exact positive-score callable used for prediction. This callable accepts the raw named columns and applies the complete saved predictor, including any selected transformations or calibration. It uses 40 reproducibly sampled training background rows rather than held-out or external patients.

For a patient, the background score plus the sum of feature contributions reconstructs the displayed score, within a checked numerical tolerance. Positive contributions raise the model score relative to the background; negative contributions lower it. Explanations describe associations learned by the model, not biological causes or advice about changing measurements. Correlated inputs and the masking assumptions affect attribution.

The implementation never substitutes an ensemble member's explanation for the displayed predictor. If explanation generation fails, the valid prediction is retained and the app reports that the explanation is unavailable.

## 9. Software architecture and interface

The shared prediction flow is:

```text
Measured inputs
  -> original-schema validation
  -> availability-based full/reduced mode selection
  -> matching saved preprocessing/classification pipeline
  -> model score and stored operating threshold
  -> binary result and exact-predictor SHAP explanation
```

| Component | Implementation responsibility |
| --- | --- |
| `schema.py` | Feature definitions, original categories, validation, and target mapping |
| `data_prep.py` | Explicit acquisition, hash verification, cohort loading, audit, external eligibility |
| `modeling.py`, `features.py`, `splitting.py` | Fold-local predictors, optional interactions, safe partitions |
| `selection.py`, `metrics.py`, `evaluate.py` | Inner selection, operating policy, nested/external evaluation, intervals |
| `train.py` | Final fitting and versioned artifacts |
| `predict.py` | Shared raw-input inference and mode routing |
| `explain.py` | Exact-predictor SHAP computation and reconstruction checks |
| `app.py` | Local Streamlit form, result display, explanations, and measured evaluation |
| `diagnostics.py`, `reporting.py` | Learning/shuffle diagnostics, plots, generated experiment report |

The form separates clinical, blood, resting ECG, exercise, and specialized-test inputs. Required measurements must be entered explicitly. The app displays the score, operating decision, threshold, mode, and model version. Out-of-training-range values are flagged without silently clipping them. Such ranges describe training support, not medical normality.

No user-entered measurements are saved by default. Labeled public-dataset examples are available for demonstration. Their descriptions refer to historical outer-fold outcomes; final refits may classify them differently. Unvalidated Low/Medium/High clinical risk labels are disabled because the trained labels are binary.

## 10. Overfitting and reliability checks

The implementation uses bounded candidate searches, regularization and tree-complexity controls, training-only transforms, nested selection, and preserved errors to reduce evaluation bias. These practices do not prove that overfitting is absent; learning behavior and generalization remain empirical questions.

Training-versus-validation measurements and learning curves are saved as descriptive diagnostics. Reliability diagrams and bin counts accompany Brier/log-loss values; a lower Brier score alone does not establish calibration. Subgroup results by recorded sex and prespecified age groups are retained with class counts. Small subgroups do not support fairness or safety claims.

| Mode | Shuffled-label held-out accuracy | Shuffled-label ROC-AUC |
| --- | --- | --- |
| Full | 59.0% | 0.607 |
| Reduced | 59.0% | 0.604 |

The shuffled-label run repeats the selection workflow after label permutation on a fixed development partition. These results are a single sanity check, not a formal permutation significance test or proof that every possible leak is absent.

![Full-mode descriptive learning curve](reports/uci-nested-v1/figures/full_learning_curve.png)

*Figure 3. Descriptive learning curve for a fixed full-mode development configuration. It is not additional confirmation data.*

## 11. Testing and reproducibility

The implementation validation record reports **32 passing automated tests**, including:

- Original target mapping and rejection of malformed or missing labels.
- Category validation, unavailable measurements, and source snapshot integrity.
- Training-only imputation and duplicate-group partition boundaries.
- Operating-threshold constraints and accuracy/F2 selection behavior.
- Final predictor save/load consistency and raw-column ordering.
- Full/reduced routing and both Streamlit submission paths.
- SHAP feature alignment and score reconstruction.
- Reconstruction of headline results from saved held-out predictions.
- Artifact corruption/schema checks and external denominator checks.

The complete pinned environment was installed in a second empty Python 3.12 environment, where all 32 tests passed. The 14-cell notebook executed successfully through a real Jupyter kernel. Three upstream SHAP/Matplotlib pending-deprecation warnings occurred during testing without affecting the checks.

Artifacts include the source hashes, complete package versions, candidate list, data partitions, predictions, operating thresholds, and strict JSON metrics. Large threshold tables use lossless `.csv.gz` compression and can be read directly with pandas. The historical prototype artifacts are preserved under `artifacts/legacy/` and are not loaded by the completed app.

### Reproduction commands

From `heart-risk-classifier/`, activate the existing environment or create a Python 3.12 environment and install `requirements-lock.txt`.

```bash
source .venv/bin/activate
python data_prep.py --download --audit
python evaluate.py --nested-cv
python train.py --fit-final
python evaluate.py --external
python evaluate.py --diagnostics
python evaluate.py --report
python -m pytest -q
streamlit run app.py
```

The included run resumes completed folds and preserves fitted/external artifacts. To make a fresh comparable run, copy `config.json`, change its `run_id`, and pass `--config your-config.json` to the evaluation and training commands. Keep the remaining settings unchanged. Evaluation requires many fits, and runtime depends on the machine.

The executed submission notebook is `notebooks/01_data_and_model.ipynb`. Notebook execution instructions and kernel registration are documented in `README.md`.

## 12. Limitations

1. **Dataset size and population:** Cleveland is a small historical clinical cohort, not a representative modern general population.
2. **Target scope:** Recorded disease presence cannot support claims about future heart attacks, ten-year risk, or outcomes not supplied by the dataset.
3. **Performance targets:** Neither the desired accuracy above 90% nor outer mean recall of 90% was achieved.
4. **External generalization:** Reduced-mode external specificity is poor; full-mode external samples are too small for robust conclusions.
5. **Missingness and selection bias:** Complete-input external evaluation excludes many records and may disproportionately retain particular patient groups.
6. **Patient overlap:** Exact feature grouping cannot prove individual identity or rule out every repeated patient because reliable patient identifiers are unavailable.
7. **Probability interpretation:** Internal calibration evidence does not establish probability validity in new populations.
8. **Explainability:** SHAP describes the predictor and its masking/background assumptions; it does not establish causality.
9. **Historical reuse:** The original prototype already informed development using Cleveland, so the revised internal evaluation is not wholly independent confirmation.
10. **Clinical status:** The application has no prospective clinical validation and is intended for coursework and demonstration.

## 13. Future work

The most useful next step is access to more representative, well-documented patient data with consistent measurements and independent validation. A prospective study would be needed to evaluate suitability for any clinical workflow.

Further research could investigate missing-test patterns, additional separately evaluated input modes, cohort shift, better probability calibration, and independently confirmed subgroup behavior. Any additional model or threshold searches after inspecting these results must be treated as new exploratory development and require fresh confirmation. Adding more algorithms until a desired score appears would not address the current evidence limitations.

## 14. Conclusion

The project delivers an end-to-end educational classifier with real source data, multiple model comparisons, training-only selection, measured uncertainty, exact-predictor explanations, and a working local interface. Logistic Regression was selected for both final input modes under the declared procedure.

The full-mode internal evaluation demonstrates the accuracy–recall trade-off: 85.5% accuracy and 81.3% recall at threshold 0.50, compared with 78.2% accuracy and 88.1% recall at recall-focused operating points. External evaluation exposes important weaknesses rather than confirming broad reliability. The project's contribution is a reproducible and transparent implementation whose claims remain within its measured evidence.

## References and evidence files

### Primary sources and methodological documentation

1. [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X). Original attribution and source definitions are retained in [data/README.md](data/README.md) and `data/raw/heart-disease.names`.
2. [scikit-learn: Common pitfalls and recommended practices](https://scikit-learn.org/stable/common_pitfalls.html).
3. [scikit-learn: Nested versus non-nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html).
4. [scikit-learn: Tuning the decision threshold](https://scikit-learn.org/stable/modules/classification_threshold.html).
5. [scikit-learn: Probability calibration](https://scikit-learn.org/stable/modules/calibration.html).
6. [SHAP: Explainer interface](https://shap.readthedocs.io/en/latest/generated/shap.Explainer.html).

The supplied Scientific Reports comparison is marked [retracted by its publisher](https://www.nature.com/articles/s41598-025-93675-1) and was excluded as supporting evidence. Other supplied papers were not used to assert performance because their full methods and publication status have not all been independently verified. Reported results from different datasets or prediction tasks were not transferred to this project.

### Local experiment evidence

- [Detailed experiment report](reports/uci-nested-v1/FINAL_REPORT.md)
- [Model card](reports/uci-nested-v1/MODEL_CARD.md)
- [Internal metrics and uncertainty](reports/uci-nested-v1/internal_metrics.json)
- [External eligibility, metrics, and uncertainty](reports/uci-nested-v1/external_metrics.json)
- [Saved outer predictions](reports/uci-nested-v1/outer_predictions.csv)
- [Implementation and validation record](IMPLEMENTATION_STATUS.md)
- [Executed notebook](notebooks/01_data_and_model.ipynb)
- [Presentation outline](PRESENTATION.md)
