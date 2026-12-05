"""二分类评价指标与训练阈值选择。"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score


def best_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """按 F1 最大化选阈值（仅在训练折上做，避免测试集泄漏）。"""
    prec, rec, thr = precision_recall_curve(y_true, scores)
    denom = prec + rec
    f1 = np.divide(2 * prec * rec, denom, out=np.zeros_like(prec), where=denom > 0)
    best = np.argmax(f1[:-1])  # 并列时取最小阈值
    return float(thr[best]), float(f1[best])


def confusion_counts(y, scores, threshold):
    return np.bincount(2 * (y == 1) + (scores >= threshold), minlength=4)


def ranked_label_hits(labels, scores):
    """累加各排名前缀的命中数，同分时保留输入顺序。"""
    return np.cumsum(labels[np.argsort(-scores, kind="stable")])


def binary_metrics(y_true: np.ndarray, scores: np.ndarray, thr: float) -> dict:
    tn, fp, fn, tp = map(int, confusion_counts(y_true, scores, thr))
    both_classes = 0 < tp + fn < len(y_true)
    return {
        "accuracy": (tp + tn) / len(y_true) if len(y_true) else float("nan"),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "roc_auc": float(roc_auc_score(y_true, scores)) if both_classes else float("nan"),
        "pr_auc": float(average_precision_score(y_true, scores)) if both_classes else float("nan"),
    }


def calibrated_metrics(y_train, train, y_test, test):
    threshold, _ = best_threshold(y_train, train)
    return binary_metrics(y_test, test, threshold) | {"threshold": threshold}
