"""Explicit binary metrics, operating policy, and patient-cluster uncertainty."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    log_loss,
    roc_auc_score,
)


def safe_div(n, d):
    return float(n / d) if d else None


def classification_metrics(y, scores, threshold=0.5, predictions=None):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    pred = (scores >= threshold).astype(int) if predictions is None else np.asarray(predictions, dtype=int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    recall, specificity = safe_div(tp, tp + fn), safe_div(tn, tn + fp)
    both = len(np.unique(y)) == 2
    return {
        "n": len(y),
        "positives": int(y.sum()),
        "negatives": int(len(y) - y.sum()),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "accuracy": safe_div(tp + tn, len(y)),
        "recall": recall,
        "specificity": specificity,
        "precision": safe_div(tp, tp + fp),
        "npv": safe_div(tn, tn + fn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
        "f2": safe_div(5 * tp, 5 * tp + 4 * fn + fp),
        "balanced_accuracy": (recall + specificity) / 2 if both else None,
        "roc_auc": float(roc_auc_score(y, scores)) if both else None,
        "average_precision": float(average_precision_score(y, scores)) if both else None,
        "brier": float(brier_score_loss(y, scores)) if len(y) else None,
        "log_loss": float(log_loss(y, scores, labels=[0, 1])) if len(y) else None,
        "undefined_metric_reason": None if both else "One or both true classes absent; inspect denominators",
    }


def threshold_table(y, scores):
    """All unique score boundaries, including an all-negative endpoint."""
    y, scores = np.asarray(y, dtype=int), np.asarray(scores, dtype=float)
    thresholds = np.unique(np.r_[0.0, scores, np.nextafter(scores.max(), np.inf)])
    pred = scores[None, :] >= thresholds[:, None]
    tp = (pred & (y == 1)).sum(axis=1)
    tn = (~pred & (y == 0)).sum(axis=1)
    fp, fn = (y == 0).sum() - tn, (y == 1).sum() - tp
    return pd.DataFrame(
        {
            "threshold": thresholds,
            "accuracy": (tp + tn) / len(y),
            "recall": tp / max(1, (y == 1).sum()),
            "specificity": tn / max(1, (y == 0).sum()),
            "f2": np.divide(
                5 * tp,
                5 * tp + 4 * fn + fp,
                out=np.zeros_like(tp, dtype=float),
                where=(5 * tp + 4 * fn + fp) != 0,
            ),
        }
    )


def pick_threshold(y, scores, config):
    table = threshold_table(y, scores)
    feasible = table[
        (table.recall >= config["recall_target"]) & (table.specificity >= config["specificity_floor"])
    ]
    status = "feasible"
    order = ["accuracy", "specificity", "f2", "threshold"]
    if feasible.empty:
        status = "recall_target_not_met"
        feasible = table[table.specificity >= config["specificity_floor"]]
        order = ["f2", "accuracy", "specificity", "threshold"]
    if feasible.empty:
        status = "specificity_floor_not_met"
        feasible = table
    best = feasible.sort_values(order, ascending=False).iloc[0].to_dict()
    return {**best, "status": status}, table


def select_candidate(rows, config):
    feasible = [r for r in rows if r["status"] == "feasible"]
    pool = feasible or [r for r in rows if r["status"] != "specificity_floor_not_met"] or rows
    if feasible:
        best_accuracy = max(r["accuracy"] for r in pool)
        pool = [r for r in pool if r["accuracy"] >= best_accuracy - config["simplicity_tolerance"]]
        return min(
            pool,
            key=lambda r: (
                config["family_order"].index(r["family"]),
                r["engineered"],
                r["calibrated"],
                -r["specificity"],
                -r["f2"],
                r["id"],
            ),
        )
    return max(pool, key=lambda r: (r["f2"], r["accuracy"], r["specificity"], r["id"]))


def mean_repeat_metrics(frame):
    records = [
        classification_metrics(g.y, g.score, predictions=g.prediction) for _, g in frame.groupby("repeat")
    ]
    keys = [
        "accuracy",
        "recall",
        "specificity",
        "precision",
        "npv",
        "f1",
        "f2",
        "balanced_accuracy",
        "roc_auc",
        "average_precision",
        "brier",
        "log_loss",
    ]
    return {
        k: float(np.mean([r[k] for r in records if r[k] is not None]))
        if any(r[k] is not None for r in records)
        else None
        for k in keys
    }


def bootstrap_intervals(frame, samples=1000, seed=2026):
    """Cluster by observed feature-group ID, retaining repeats; intervals conditional on CV fits."""
    rng = np.random.default_rng(seed)
    groups = [g for _, g in frame.groupby("group_id", sort=True)]
    values = []
    for _ in range(samples):
        boot = pd.concat([groups[i] for i in rng.integers(0, len(groups), len(groups))], ignore_index=True)
        values.append(mean_repeat_metrics(boot))
    result = {}
    for key in values[0]:
        valid = [v[key] for v in values if v[key] is not None]
        result[key] = [float(v) for v in np.quantile(valid, [0.025, 0.975])] if valid else None
    return result


def wilson_interval(successes, total):
    if not total:
        return None
    z, p = 1.959963984540054, successes / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return [float(center - half), float(center + half)]
