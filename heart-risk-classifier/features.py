"""Experimental interactions, not validated clinical risk scores."""

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

ADDED_FEATURES = ["hr_fraction", "oldpeak_per_100hr", "n_risk_factors"]


def build_features(df):
    out = df.copy()
    out["hr_fraction"] = out.thalach / np.maximum(220 - out.age, 1)
    out["oldpeak_per_100hr"] = out.oldpeak * 100 / np.maximum(out.thalach, 1)
    out["n_risk_factors"] = sum(
        [
            (out.fbs >= 1).astype(int),
            (out.chol >= 240).astype(int),
            (out.trestbps > 140).astype(int),
            (out.exang == 1).astype(int),
            (out.oldpeak > 0).astype(int),
        ]
    )
    return out


class FeatureBuilder(TransformerMixin, BaseEstimator):
    def __init__(self, enabled=False):
        self.enabled = enabled

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return build_features(X) if self.enabled else X.copy()
