"""Classification metrics implemented from scratch (numpy only).

Precision / recall / F1, ROC-AUC (Mann-Whitney rank statistic with tie
correction), PR-AUC as average precision (step-wise area under the
precision-recall curve), and per-anomaly-type recall.
"""

from __future__ import annotations

import numpy as np


def precision_recall_f1(y_true, y_pred) -> dict:
    """Precision, recall, F1 plus the raw confusion counts."""
    y_true = np.asarray(y_true).astype(bool)
    y_pred = np.asarray(y_pred).astype(bool)
    tp = int(np.sum(y_true & y_pred))
    fp = int(np.sum(~y_true & y_pred))
    fn = int(np.sum(y_true & ~y_pred))
    tn = int(np.sum(~y_true & ~y_pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def roc_auc(y_true, scores) -> float:
    """ROC-AUC via the rank (Mann-Whitney U) statistic, ties averaged."""
    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(y_true.sum())
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):  # assign average rank to tied scores
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # 1-based average rank
        i = j + 1
    rank_sum_pos = ranks[y_true].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_curve(y_true, scores):
    """Precision-recall curve points (recall, precision) sorted by score."""
    y_true = np.asarray(y_true).astype(bool)
    scores = np.asarray(scores, dtype=float)
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(~y_sorted)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(int(y_true.sum()), 1)
    return recall, precision


def pr_auc(y_true, scores) -> float:
    """PR-AUC as average precision: sum of (delta recall * precision)."""
    recall, precision = pr_curve(y_true, scores)
    recall_prev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - recall_prev) * precision))


def evaluate_scores(y_true, scores, threshold: float) -> dict:
    """Full metric bundle for a score array at a decision threshold."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    out = precision_recall_f1(y_true, scores >= threshold)
    out["roc_auc"] = roc_auc(y_true, scores)
    out["pr_auc"] = pr_auc(y_true, scores)
    return out


def per_type_recall(y_pred, anomaly_types) -> dict:
    """Recall broken down by anomaly type (labelled lines only)."""
    y_pred = np.asarray(y_pred).astype(bool)
    result = {}
    for atype in sorted({t for t in anomaly_types if t}):
        mask = np.array([t == atype for t in anomaly_types])
        result[atype] = {
            "recall": float(y_pred[mask].mean()) if mask.any() else 0.0,
            "lines": int(mask.sum()),
            "detected": int(y_pred[mask].sum()),
        }
    return result
