# Implementation and validation record

Completed on 13 November 2026. The original `IMPLEMENTATION_PLAN.md` is retained as the pre-experiment plan; this file records the delivered implementation and its limits.

## Delivered

- Official UCI snapshot cached unchanged, with source archive, original definitions, hashes, offline verification, and measured audit of all four cohorts.
- Strict original category/target validation; missing target labels cannot become healthy cases.
- Fold-local preprocessing, bounded 48-configuration comparison, nested selection, recall/specificity operating policy, calibration comparisons, and separate full/reduced predictors.
- Two repeats of five outer folds per mode, four inner folds, saved patient predictions, thresholds, candidates, partitions, metrics, intervals, and diagnostics.
- Training-only final selection and fitted versioned artifacts; independent external scoring after artifact freeze with explicit eligibility/exclusion records.
- Shared app/notebook inference, correct test terminology, unknown-value handling, raw-input exact-predictor permutation SHAP, and version/hash checks.
- Streamlit application, executed 14-cell notebook, final report, model card, plots, data attribution, README, dependency lock, presentation outline, and preserved historical artifacts.

## Measured performance

Full mode: 78.2% accuracy, 88.1% recall, 69.8% specificity at the selected operating points, versus 85.5% accuracy and 81.3% recall at threshold 0.50. Reduced mode: 74.1% accuracy, 87.4% recall, 62.8% specificity at its operating points.

Accuracy above 90% and outer recall of 90% were **not achieved**. The initial targets and search budget were not changed after seeing results. External reduced-mode specificity was poor: 29.6% in the eligible Hungarian subset and 10.0% in the eligible VA subset. Full-mode external eligible samples were too small for inference; Switzerland was incompatible. This completes the educational implementation, not clinical validation.

## Verification evidence

- **32 automated tests passed**, including app submissions in both modes, SHAP additivity, saved-result reconstruction, fold-local transforms, selection boundaries, malformed targets, category remappings, corrupted artifacts, and tampered source snapshots.
- The pinned 83-package environment was independently installed into a second empty Python 3.12 environment using cached distributions; all 32 tests passed there.
- The notebook executed successfully through a real Jupyter kernel, with execution counts and outputs preserved. Kernel registration is local to the project's environment.
- Ruff lint/format checks and `git diff --check` are part of final verification.
- SHAP emitted three upstream Matplotlib pending-deprecation warnings during tests; they did not affect checks or outputs.

Commands used, from the project folder with its environment active:

```bash
python data_prep.py --download --audit
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/heart-mpl python evaluate.py --nested-cv
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train.py --fit-final
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python evaluate.py --external
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/heart-mpl python evaluate.py --diagnostics
python evaluate.py --report
python -m pytest -q
```

Notebook execution used `nbclient.NotebookClient` with the registered `heart-risk-classifier` kernel and the notebook directory as its working directory. `execute_notebook.py` packages that same execution path.

Training-relevant module hashes are preserved in the frozen protocol and final artifact metadata. Later app/documentation changes and the single-class bootstrap reporting fix are reflected in current source files; the estimator, feature, schema, selection, and splitting implementations remain consistent with the frozen run. Large threshold CSVs are losslessly compressed for storage; their numerical contents are unchanged. No additional score search was performed after evaluation.

## Boundaries

The project is local and requires no backend or database. No OCR, scan reading, ECG waveform model, deployment, or clinical-use claim is included. Other unverified supplied papers were not used to justify performance. The retracted Scientific Reports comparison is explicitly excluded. Remaining research needs are more representative data, better external generalization, and prospective independent validation.
