import numpy as np

from metrics import classification_metrics, pick_threshold, select_candidate
from modeling import candidate_configurations
from selection import select_model
from splitting import make_splits


def test_operating_threshold_matches_bruteforce(config):
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.4, 0.45, 0.8, 0.3, 0.6, 0.7, 0.8, 0.9])
    best, table = pick_threshold(y, scores, config)
    feasible = table[(table.recall >= 0.9) & (table.specificity >= 0.6)]
    if len(feasible):
        assert best["accuracy"] == feasible.accuracy.max()
    else:
        assert best["status"] == "recall_target_not_met"
    assert table.iloc[0].specificity == 0  # Always-positive fails specificity floor.
    assert table.iloc[-1].recall == 0


def test_metrics_counts_and_undefined():
    m = classification_metrics([0, 0, 1, 1], [0.1, 0.9, 0.2, 0.8])
    assert m["confusion_matrix"] == [[1, 1], [1, 1]]
    assert m["accuracy"] == m["recall"] == m["specificity"] == 0.5
    single = classification_metrics([1, 1], [0.2, 0.8])
    assert single["specificity"] is None and single["roc_auc"] is None


def test_lr_can_win(config):
    rows = [
        {
            "id": f,
            "family": f,
            "engineered": False,
            "calibrated": False,
            "accuracy": a,
            "specificity": 0.7,
            "f2": 0.9,
            "status": "feasible",
        }
        for f, a in [("logistic", 0.85), ("forest", 0.83)]
    ]
    assert select_candidate(rows, config)["family"] == "logistic"


def test_outer_values_and_labels_cannot_change_selection(small_frame, config, lr_candidate):
    X, y = small_frame
    tr, te = make_splits(X, y, 2, 42)[0]
    winner, _, _ = select_model(X.iloc[tr], y.iloc[tr], "full", config, [lr_candidate], 42)
    changed_X, changed_y = X.copy(), y.copy()
    changed_X.loc[te, "chol"] = 99999
    changed_y.loc[te] = 1 - changed_y.loc[te]
    other, _, _ = select_model(changed_X.iloc[tr], changed_y.iloc[tr], "full", config, [lr_candidate], 42)
    assert winner == other


def test_frozen_candidates_bounded(config):
    a = candidate_configurations(config)
    assert a == candidate_configurations(config)
    assert set(c["family"] for c in a) == set(config["family_order"])
    assert len(a) <= 4 * config["candidates_per_family"]


def test_single_class_bootstrap_has_explicit_undefined_metrics():
    import pandas as pd

    from metrics import bootstrap_intervals

    frame = pd.DataFrame({"group_id": ["a"], "repeat": [0], "y": [1], "score": [0.8], "prediction": [1]})
    intervals = bootstrap_intervals(frame, samples=5)
    assert intervals["accuracy"] == [1.0, 1.0]
    assert intervals["specificity"] is None
    assert intervals["roc_auc"] is None
