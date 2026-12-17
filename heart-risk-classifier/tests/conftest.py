import numpy as np
import pandas as pd
import pytest

from common import load_config
from data_prep import development_data
from modeling import make_estimator
from schema import COLUMNS


@pytest.fixture
def config():
    cfg = load_config()
    cfg.update(
        n_jobs=1,
        outer_folds=2,
        inner_folds=2,
        calibration_folds=2,
        seeds=[42],
        candidates_per_family=1,
        bootstrap_samples=20,
    )
    return cfg


@pytest.fixture
def real_data():
    return development_data()


@pytest.fixture
def small_frame():
    rng = np.random.default_rng(7)
    rows = []
    for i in range(48):
        rows.append(
            dict(
                age=35 + i,
                sex=i % 2,
                cp=1 + i % 4,
                trestbps=110 + i,
                chol=160 + 2 * i,
                fbs=i % 2,
                restecg=i % 3,
                thalach=170 - i,
                exang=i % 2,
                oldpeak=float(rng.uniform(0, 3)),
                slope=1 + i % 3,
                ca=i % 4,
                thal=[3, 6, 7][i % 3],
            )
        )
    return pd.DataFrame(rows, columns=COLUMNS), pd.Series([i % 2 for i in range(48)])


@pytest.fixture
def lr_candidate():
    return {
        "id": "test-lr",
        "family": "logistic",
        "params": {"C": 1, "class_weight": None},
        "engineered": False,
        "calibrated": False,
    }


@pytest.fixture
def fitted_model(small_frame, config, lr_candidate):
    X, y = small_frame
    return make_estimator(lr_candidate, "full", config).fit(X, y)
