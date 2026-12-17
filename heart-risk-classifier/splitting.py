"""Deterministic, feature-group-safe partitions shared by every evaluation level."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold


def raw_groups(X):
    return pd.util.hash_pandas_object(X.fillna(-99999).astype(float), index=False).astype(str).to_numpy()


def make_splits(X, y, folds, seed, groups=None):
    groups = raw_groups(X) if groups is None else np.asarray(groups)
    y = np.asarray(y)
    available = min(len(np.unique(groups[y == c])) for c in (0, 1))
    n = min(folds, available)
    if n < 2:
        raise ValueError("Insufficient class/groups for cross-validation")
    if len(np.unique(groups)) == len(groups):
        cv = StratifiedKFold(n, shuffle=True, random_state=seed)
        splits = list(cv.split(X, y))
    else:
        splits = list(StratifiedGroupKFold(n, shuffle=True, random_state=seed).split(X, y, groups))
    for train, test in splits:
        if set(groups[train]) & set(groups[test]):
            raise AssertionError("Feature-group leakage")
        if len(np.unique(y[train])) != 2 or len(np.unique(y[test])) != 2:
            raise ValueError("Partition missing a class; choose fewer folds before scoring")
    return splits
