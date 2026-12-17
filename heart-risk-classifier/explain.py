"""SHAP on the exact raw-input positive-score function, including calibration."""

import numpy as np
import pandas as pd
import shap

from modeling import positive_scores
from schema import LABELS


def make_explainer(artifact):
    columns = artifact["metadata"]["columns"]

    def predict_function(matrix):
        return positive_scores(artifact["model"], pd.DataFrame(matrix, columns=columns))

    background = artifact["background"][columns].to_numpy(dtype=float)
    masker = shap.maskers.Independent(background, max_samples=len(background))
    return shap.Explainer(predict_function, masker, algorithm="permutation", feature_names=columns, seed=2026)


def explain_patient(artifact, raw, explainer=None, permutations=5):
    columns = artifact["metadata"]["columns"]
    row = pd.DataFrame([{c: raw[c] for c in columns}], columns=columns).astype(float)
    explainer = explainer or make_explainer(artifact)
    result = explainer(row.to_numpy(), max_evals=(2 * len(columns) + 1) * permutations, silent=True)
    values = np.asarray(result.values[0], dtype=float)
    baseline = float(np.asarray(result.base_values).reshape(-1)[0])
    score = float(positive_scores(artifact["model"], row)[0])
    residual = abs(baseline + float(values.sum()) - score)
    if residual > 1e-6:
        raise ValueError(f"Explanation does not reconstruct displayed score (residual={residual})")
    features = [
        {
            "feature": c,
            "label": LABELS[c],
            "value": float(row[c].iloc[0]),
            "contribution": float(v),
            "direction": "raises score" if v > 0 else "lowers score" if v < 0 else "neutral",
        }
        for c, v in zip(columns, values)
    ]
    features.sort(key=lambda f: abs(f["contribution"]), reverse=True)
    return {
        "score": score,
        "base_value": baseline,
        "additivity_residual": residual,
        "output_units": "model score (probability scale)",
        "features": features,
        "limitation": "Associations in the model, not causes of disease; correlated inputs affect attribution.",
    }
