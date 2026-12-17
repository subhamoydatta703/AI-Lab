import pytest

from explain import explain_patient
from modeling import make_estimator
from schema import COLUMNS


@pytest.mark.parametrize("calibrated", [False, True])
def test_exact_score_additivity(small_frame, config, lr_candidate, calibrated):
    X, y = small_frame
    model = make_estimator({**lr_candidate, "calibrated": calibrated}, "full", config).fit(X, y)
    artifact = {"model": model, "background": X.iloc[:8], "metadata": {"columns": COLUMNS}}
    result = explain_patient(artifact, X.iloc[9].to_dict(), permutations=1)
    assert result["additivity_residual"] < 1e-6
    assert set(f["feature"] for f in result["features"]) == set(COLUMNS)
