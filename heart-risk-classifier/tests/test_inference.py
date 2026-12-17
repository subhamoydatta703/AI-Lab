import numpy as np
import pytest

from predict import predict_patient, select_mode
from schema import COLUMNS


def test_availability_routing(small_frame):
    raw = small_frame[0].iloc[0].to_dict()
    assert select_mode(raw) == "full"
    raw["thal"] = None
    assert select_mode(raw) == "reduced"
    raw["thal"] = 2
    with pytest.raises(ValueError):
        select_mode(raw)


def test_shared_predictor(fitted_model, small_frame):
    raw = small_frame[0].iloc[0].to_dict()
    artifact = {
        "model": fitted_model,
        "metadata": {
            "mode": "full",
            "columns": COLUMNS,
            "threshold": 0.3,
            "selection_status": "feasible",
            "score_bands": [0.2, 0.8],
            "show_score_bands": False,
            "numeric_support": {},
            "run_id": "test",
            "candidate": {"id": "test"},
        },
    }
    result = predict_patient(raw, artifact=artifact)
    assert result["score"] == fitted_model.predict_proba(small_frame[0].iloc[:1])[0, 1]
    assert result["prediction"] == int(result["score"] >= 0.3)
    assert result["illustrative_band"] is None
    raw["age"] = np.nan
    with pytest.raises(ValueError):
        predict_patient(raw, artifact=artifact)
