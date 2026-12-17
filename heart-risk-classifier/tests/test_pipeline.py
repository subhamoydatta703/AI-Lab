import pickle

import numpy as np

from modeling import make_estimator, positive_scores
from splitting import make_splits, raw_groups


def test_imputation_uses_training_only(small_frame, config, lr_candidate):
    X, y = small_frame
    X.loc[0, "chol"] = np.nan
    model = make_estimator(lr_candidate, "full", config).fit(X.iloc[:32], y.iloc[:32])
    before = model.named_steps["impute"].num_.statistics_.copy()
    holdout = X.iloc[32:].copy()
    holdout["chol"] = 10000
    positive_scores(model, holdout)
    np.testing.assert_array_equal(before, model.named_steps["impute"].num_.statistics_)
    idx = model.named_steps["impute"].numeric_.index("chol")
    assert before[idx] == X.iloc[:32].chol.median()


def test_clone_save_and_column_order(fitted_model, small_frame):
    X, _ = small_frame
    restored = pickle.loads(pickle.dumps(fitted_model))
    np.testing.assert_allclose(
        positive_scores(fitted_model, X), positive_scores(restored, X[X.columns[::-1]])
    )


def test_duplicate_groups_never_cross(small_frame):
    X, y = small_frame
    X.loc[1] = X.loc[0]
    groups = raw_groups(X)
    for tr, te in make_splits(X, y, 3, 42):
        assert not set(groups[tr]) & set(groups[te])


def test_calibration_is_group_safe(small_frame, config, lr_candidate):
    X, y = small_frame
    X.loc[2] = X.loc[0]
    model = make_estimator({**lr_candidate, "calibrated": True}, "full", config).fit(X, y)
    groups = raw_groups(X)
    for tr, te in model.model_.cv:
        assert not set(groups[tr]) & set(groups[te])
    assert np.isfinite(positive_scores(model, X)).all()
