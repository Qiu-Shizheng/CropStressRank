from __future__ import annotations

import numpy as np


def budget_recall(y, scores, fraction=0.2):
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or scores.shape != y.shape or not len(y):
        raise ValueError("Aligned nonempty one-dimensional arrays required")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(scores).all() or not 0 < fraction <= 1:
        raise ValueError("Invalid labels, scores or budget")
    if not y.sum():
        return float("nan")
    budget = max(1, int(np.ceil(len(y) * fraction)))
    threshold = np.partition(scores, len(scores) - budget)[len(scores) - budget]
    above, tied = scores > threshold, scores == threshold
    expected_hits = y[above].sum() + (budget - above.sum()) * y[tied].mean()
    return float(expected_hits / y.sum())


def classification_metrics(y, scores, threshold):
    from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
    y, scores = np.asarray(y), np.asarray(scores, dtype=float)
    if y.ndim != 1 or len(y) == 0 or len(np.unique(y)) != 2 or not np.isin(y, [0, 1]).all():
        raise ValueError("Both observed classes are required for classification metrics")
    if scores.shape != y.shape or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Scores must be aligned finite values in [0,1]")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Threshold must be a finite validation-selected probability")
    pred = scores >= threshold
    ap = average_precision_score(y, scores)
    result = {"n": len(y), "positive": int(y.sum()), "prevalence": float(y.mean()), "ap": float(ap), "ap_lift": float(ap / y.mean()), "auroc": float(roc_auc_score(y, scores)), "precision": float(precision_score(y, pred, zero_division=0)), "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)), "mcc": float(matthews_corrcoef(y, pred)), "balanced_accuracy": float(balanced_accuracy_score(y, pred)), "brier": float(brier_score_loss(y, scores)), "threshold": float(threshold)}
    for suffix, fraction in (("05", 0.05), ("10", 0.1), ("20", 0.2)):
        budget = max(1, int(np.ceil(len(y) * fraction)))
        recall = budget_recall(y, scores, fraction)
        result.update({f"top{suffix}_recall": recall, f"top{suffix}_budget": budget, f"top{suffix}_random_recall": budget / len(y), f"top{suffix}_recall_lift": recall / (budget / len(y))})
    return result


def regression_metrics(y, predictions):
    from scipy.stats import spearmanr
    y, predictions = np.asarray(y, dtype=float), np.asarray(predictions, dtype=float)
    if y.ndim != 1 or predictions.shape != y.shape or len(y) < 2:
        raise ValueError("Regression metrics require at least two aligned observations")
    if not np.isfinite(y).all() or not np.isfinite(predictions).all():
        raise ValueError("Regression values must be finite")
    errors = predictions - y
    target_varies = bool(np.ptp(y) > 0)
    both_vary = target_varies and bool(np.ptp(predictions) > 0)
    return {"n": len(y), "mse": float(np.mean(errors**2)), "mae": float(np.mean(np.abs(errors))), "r2": float(1 - np.sum(errors**2) / np.sum((y - y.mean())**2)) if target_varies else None, "pearson": float(np.corrcoef(y, predictions)[0, 1]) if both_vary else None, "spearman": float(spearmanr(y, predictions).statistic) if both_vary else None}
