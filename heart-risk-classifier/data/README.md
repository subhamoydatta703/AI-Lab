# Data provenance

The unchanged source files and archive in `raw/` come from the [UCI Heart Disease dataset](https://archive.ics.uci.edu/dataset/45/heart+disease), DOI [10.24432/C52P4X](https://doi.org/10.24432/C52P4X). UCI publishes the dataset under CC BY 4.0. `manifest.json` records the retrieval time, exact URL, parsing rules, and SHA-256 hashes. `data_audit.json` records measured contents of all four processed files. Acquisition is explicit; training uses the hash-verified offline snapshot.

Credit the original investigators: Andras Janosi (Hungarian Institute of Cardiology), William Steinbrunn (University Hospital Zurich), Matthias Pfisterer (University Hospital Basel), and Robert Detrano (VA Medical Center Long Beach and Cleveland Clinic Foundation). The donated `heart-disease.names` file preserves the original attribution request and definitions.

Original publication: Detrano R, Janosi A, Steinbrunn W, et al. *International application of a new probability algorithm for the diagnosis of coronary artery disease*. American Journal of Cardiology, 1989;64:304–310. This project uses the dataset and does not claim to reproduce that paper's experiments.

The target is original `num`: 0 means absence, 1–4 mean presence. It is not a future cardiac event label. `?` is missing. A target must be present and valid before binarization. Original category coding is preserved; no Kaggle remapping, synthetic patients, or oversampling is used.

`processed/cleveland.csv` is a deterministic readable copy with cohort/row identifiers; it is not the authoritative raw source. No patient names or identifiers are used. The row IDs are project-local source-line IDs.

External eligibility is intentionally conservative: complete supported inputs for each input mode, valid target/category/numeric values, no exact feature overlap with development, and one vote per exact within-center feature group. Nonpositive blood pressure, cholesterol, or achieved heart rate is not a supported measured input. Negative ST-depression values are outside this project's supported Cleveland schema and excluded from this external check rather than clipped. Exclusion reasons can overlap. These choices were made before external performance scoring and cause selection bias; results do not apply to excluded records. No entirely missing report is replaced with a normal value.

Switzerland records cholesterol as zero in every row, so it cannot support either implemented mode under these requirements. Extremely few full-mode external records may be eligible. See `reports/<run-id>/external_metrics.json` for actual denominators and intervals.
