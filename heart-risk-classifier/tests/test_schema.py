import numpy as np
import pandas as pd
import pytest

from data_prep import verify_snapshot
from schema import binary_target, validate_features


def test_original_target_mapping():
    assert binary_target(pd.Series([0, 1, 2, 3, 4])).tolist() == [0, 1, 1, 1, 1]
    for bad in ([0, None], [0, -1], [0, 5], [0, "invalid"]):
        with pytest.raises((ValueError, TypeError)):
            binary_target(pd.Series(bad))


@pytest.mark.parametrize(
    "column,value",
    [("cp", 0), ("thal", 2), ("age", np.inf), ("chol", 0), ("oldpeak", -1), ("sex", "invalid")],
)
def test_invalid_inputs_fail(small_frame, column, value):
    X, _ = small_frame
    X = X.astype(object)
    X.loc[0, column] = value
    with pytest.raises((ValueError, TypeError)):
        validate_features(X)


def test_unknown_preserved(small_frame):
    X, _ = small_frame
    X.loc[0, "thal"] = np.nan
    assert np.isnan(validate_features(X).loc[0, "thal"])
    with pytest.raises(ValueError, match="thal"):
        validate_features(X, allow_missing=False)


def test_real_snapshot(real_data):
    df, X, y = real_data
    assert len(X) == len(y) == len(df) == 303
    assert set(y) == {0, 1}
    assert verify_snapshot()["sha256"]
