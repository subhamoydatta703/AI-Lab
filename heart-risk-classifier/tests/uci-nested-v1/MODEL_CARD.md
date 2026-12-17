# Model card

Run `uci-nested-v1`

**Use:** college education and local demonstration of coronary disease-presence classification. **Not intended for:** diagnosis, treatment decisions, population screening, or future-event risk estimation.

**Data:** original UCI Cleveland, 303 patients; no synthetic data or oversampling. Historical clinical referral population, not a representative modern general population.

**Inputs:** original UCI coding; full 13 inputs or reduced 11 inputs without `ca`/`thal`. Reduced mode still requires exercise-test measurements. Missing source cells are imputed within training; user-required measurements cannot be invented.

**Selection:** fixed bounded search, repeated nested CV, recall target 0.90 and specificity floor 0.60; neither is a medically validated requirement.

| Mode | Accuracy | Recall | Specificity | Precision | F1 | F2 | ROC-AUC | AP | Brier |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| full | 78.2% | 88.1% | 69.8% | 71.3% | 78.8% | 84.1% | 0.907 | 0.906 | 0.118 |
| reduced | 74.1% | 87.4% | 62.8% | 66.6% | 75.6% | 82.3% | 0.859 | 0.845 | 0.152 |

**Uncertainty and external evidence:** see `FINAL_REPORT.md` and JSON results, including eligibility exclusions. No generalization guarantee.

**Explanations:** permutation SHAP on the complete saved positive-score function, including calibration, with 40 training background rows. Model-score associations are not causal effects.

**Presentation:** illustrative score bands disabled by default. A low score does not rule out disease.

**Privacy:** entered app measurements are not stored. Only public de-identified benchmark data and its row IDs are retained in evaluation records.

**Reproducibility:** exact Python/package versions, dataset hashes, fitted artifact hashes and configuration in adjacent files. Trusted local pickle files only.
