"""Original UCI coding shared by the loader, app, inference, and tests."""

import numpy as np
import pandas as pd

COLUMNS = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]
CATEGORIES = {
    "sex": [0, 1],
    "cp": [1, 2, 3, 4],
    "fbs": [0, 1],
    "restecg": [0, 1, 2],
    "exang": [0, 1],
    "slope": [1, 2, 3],
    "ca": [0, 1, 2, 3],
    "thal": [3, 6, 7],
}
NUMERIC = [c for c in COLUMNS if c not in CATEGORIES]
MODES = {"full": COLUMNS, "reduced": [c for c in COLUMNS if c not in ("ca", "thal")]}
LABELS = {
    "age": "Age (years)",
    "sex": "Recorded sex",
    "cp": "Chest-pain type",
    "trestbps": "Resting blood pressure (mmHg)",
    "chol": "Total cholesterol (mg/dL)",
    "fbs": "Fasting blood sugar >120 mg/dL",
    "restecg": "Resting ECG",
    "thalach": "Exercise maximum heart rate (bpm)",
    "exang": "Exercise-induced angina",
    "oldpeak": "Exercise ST depression (original UCI scale)",
    "slope": "Peak-exercise ST slope",
    "ca": "Vessels colored by fluoroscopy",
    "thal": "Thallium stress-test result",
}
OPTIONS = {
    "sex": {0: "Female", 1: "Male"},
    "cp": {1: "Typical angina", 2: "Atypical angina", 3: "Non-anginal pain", 4: "Asymptomatic"},
    "fbs": {0: "No", 1: "Yes"},
    "exang": {0: "No", 1: "Yes"},
    "restecg": {0: "Normal", 1: "ST-T abnormality", 2: "Probable/definite LV hypertrophy"},
    "slope": {1: "Upsloping", 2: "Flat", 3: "Downsloping"},
    "ca": {i: str(i) for i in range(4)},
    "thal": {3: "Normal", 6: "Fixed defect", 7: "Reversible defect"},
}


def validate_features(frame, mode="full", allow_missing=True):
    missing = set(MODES[mode]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    out = frame.loc[:, MODES[mode]].copy().replace("?", np.nan)
    for c in out:
        out[c] = pd.to_numeric(out[c], errors="raise").astype(float)
        if np.isinf(out[c]).any():
            raise ValueError(f"{c}: infinite values are invalid")
        if c in CATEGORIES and not out[c].dropna().isin(CATEGORIES[c]).all():
            raise ValueError(f"{c}: expected original UCI codes {CATEGORIES[c]}")
        if c in NUMERIC and (out[c].dropna() < 0).any():
            raise ValueError(f"{c}: negative values are outside the supported schema")
        if c in ("age", "trestbps", "chol", "thalach") and (out[c] == 0).any():
            raise ValueError(f"{c}: zero is not a measured value")
    if not allow_missing and out.isna().any().any():
        unknown = out.columns[out.isna().any()].tolist()
        raise ValueError(f"Required measurements are unknown: {', '.join(unknown)}")
    return out


def binary_target(values):
    raw = pd.to_numeric(values, errors="raise")
    if raw.isna().any() or not raw.isin([0, 1, 2, 3, 4]).all():
        raise ValueError("Target must contain original nonmissing UCI labels 0–4")
    return (raw > 0).astype(int).rename("target")
