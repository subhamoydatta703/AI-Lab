"""Serializable fold-local preprocessing and frozen, bounded candidate definitions."""

import itertools

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from features import ADDED_FEATURES, FeatureBuilder
from schema import CATEGORIES, MODES, NUMERIC, validate_features
from splitting import make_splits


class GroupCalibratedClassifier(ClassifierMixin, BaseEstimator):
    """Build calibration folds at fit time so duplicate feature groups stay together."""

    def __init__(self, estimator, folds=3, seed=2026):
        self.estimator = estimator
        self.folds = folds
        self.seed = seed

    def fit(self, X, y):
        splits = make_splits(X, y, self.folds, self.seed)
        self.model_ = CalibratedClassifierCV(
            clone(self.estimator), method="sigmoid", cv=splits, ensemble=True, n_jobs=1
        ).fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class FrameImputer(TransformerMixin, BaseEstimator):
    """Learn medians/modes inside each fit and retain raw named columns."""

    def __init__(self, mode="full"):
        self.mode = mode

    def fit(self, X, y=None):
        X = validate_features(X, self.mode)
        if X.isna().all().any():
            raise ValueError("Entirely missing predictor in training fold")
        self.columns_ = MODES[self.mode]
        self.numeric_ = [c for c in self.columns_ if c in NUMERIC]
        self.categorical_ = [c for c in self.columns_ if c in CATEGORIES]
        self.num_ = SimpleImputer(strategy="median").fit(X[self.numeric_])
        self.cat_ = SimpleImputer(strategy="most_frequent").fit(X[self.categorical_])
        return self

    def transform(self, X):
        X = validate_features(X, self.mode).copy()
        X[self.numeric_] = self.num_.transform(X[self.numeric_])
        X[self.categorical_] = self.cat_.transform(X[self.categorical_])
        return X[self.columns_]


def candidate_configurations(config):
    """Sample once without replacement; include both calibration and feature variants."""
    spaces = {
        "logistic": {"C": [0.01, 0.1, 1.0, 10.0], "class_weight": [None, "balanced"]},
        "forest": {
            "n_estimators": [200],
            "max_depth": [3, 5, 8, None],
            "min_samples_leaf": [2, 4, 8],
            "max_features": ["sqrt", 0.7],
            "class_weight": [None, "balanced"],
        },
        "svm": {"C": [0.1, 1.0, 10.0], "gamma": ["scale", 0.01, 0.1], "class_weight": [None, "balanced"]},
        "boosting": {
            "n_estimators": [50, 100],
            "learning_rate": [0.03, 0.1],
            "max_depth": [1, 2],
            "min_samples_leaf": [5, 10],
        },
    }
    rng = np.random.default_rng(config["candidate_seed"])
    result = []
    for family in config["family_order"]:
        space = spaces[family]
        possibilities = []
        for values in itertools.product(*space.values()):
            for engineered in (False, True):
                for calibrated in [True] if family == "svm" else [False, True]:
                    possibilities.append(
                        {
                            "family": family,
                            "params": dict(zip(space, values)),
                            "engineered": engineered,
                            "calibrated": calibrated,
                        }
                    )
        indices = rng.choice(
            len(possibilities), size=min(config["candidates_per_family"], len(possibilities)), replace=False
        )
        chosen = [possibilities[int(i)] for i in indices]
        # Frozen baseline anchor makes LR coverage independent of the random sample.
        if family == "logistic":
            chosen[0] = {
                "family": family,
                "params": {"C": 1.0, "class_weight": None},
                "engineered": False,
                "calibrated": False,
            }
        seen = set()
        for c in chosen:
            signature = repr(c)
            if signature in seen:
                continue
            seen.add(signature)
            result.append({"id": f"{family}-{len(seen):02d}", **c})
    return result


def make_estimator(candidate, mode, config):
    family, params = candidate["family"], candidate["params"]
    seed = config["candidate_seed"]
    if family == "logistic":
        clf = LogisticRegression(**params, max_iter=3000, random_state=seed)
    elif family == "forest":
        clf = RandomForestClassifier(**params, random_state=seed, n_jobs=1)
    elif family == "svm":
        clf = SVC(**params, probability=False, random_state=seed)
    elif family == "boosting":
        clf = GradientBoostingClassifier(**params, random_state=seed)
    else:
        raise ValueError(f"Unsupported family: {family}")
    numeric = [c for c in MODES[mode] if c in NUMERIC]
    if candidate["engineered"]:
        numeric += ADDED_FEATURES
    cat = [c for c in MODES[mode] if c in CATEGORIES]
    pre = ColumnTransformer(
        [
            ("num", StandardScaler() if family in ("logistic", "svm") else "passthrough", numeric),
            (
                "cat",
                OneHotEncoder(
                    categories=[CATEGORIES[c] for c in cat], handle_unknown="error", sparse_output=False
                ),
                cat,
            ),
        ]
    )
    pipe = Pipeline(
        [
            ("impute", FrameImputer(mode)),
            ("features", FeatureBuilder(candidate["engineered"])),
            ("encode", pre),
            ("classifier", clf),
        ]
    )
    if candidate["calibrated"]:
        return GroupCalibratedClassifier(pipe, config["calibration_folds"], seed)
    return pipe


def positive_scores(model, X):
    index = list(model.classes_).index(1)
    return model.predict_proba(X)[:, index]
