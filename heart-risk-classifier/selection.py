"""Inner-fold selection: configurations and thresholds never see outer evaluation rows."""

import numpy as np
from joblib import Parallel, delayed, parallel_config

from metrics import classification_metrics, pick_threshold, select_candidate
from modeling import make_estimator, positive_scores
from splitting import make_splits


def score_candidate(candidate, X, y, mode, config, splits):
    scores = np.full(len(y), np.nan)
    for train, val in splits:
        estimator = make_estimator(candidate, mode, config)
        estimator.fit(X.iloc[train], y.iloc[train])
        scores[val] = positive_scores(estimator, X.iloc[val])
    if not np.isfinite(scores).all():
        raise AssertionError("Incomplete OOF scores")
    chosen, thresholds = pick_threshold(y, scores, config)
    metrics = classification_metrics(y, scores, chosen["threshold"])
    row = {
        **candidate,
        **chosen,
        "oof_brier": metrics["brier"],
        "oof_log_loss": metrics["log_loss"],
        "oof_roc_auc": metrics["roc_auc"],
        "oof_average_precision": metrics["average_precision"],
    }
    return row, thresholds


def select_model(X, y, mode, config, candidates, seed, splits=None):
    splits = make_splits(X, y, config["inner_folds"], seed) if splits is None else splits
    with parallel_config(backend="loky", inner_max_num_threads=1):
        results = Parallel(n_jobs=config["n_jobs"])(
            delayed(score_candidate)(c, X, y, mode, config, splits) for c in candidates
        )
    rows = [r for r, _ in results]
    winner = select_candidate(rows, config)
    tables = []
    for row, (_, table) in zip(rows, results):
        table = table.copy()
        table["candidate_id"] = row["id"]
        tables.append(table)
    return winner, rows, tables
