"""Classification metrics from scratch: accuracy, Cohen's kappa, F1.

Cohen's kappa is the standard agreement statistic in sleep scoring, where a
classifier is compared against a human scorer; it corrects accuracy for the
agreement expected by chance given the class marginals.
"""
from __future__ import annotations

import numpy as np


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                     n_classes: int) -> np.ndarray:
    """Rows = true stage, columns = predicted stage."""
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1
    return cm


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.asarray(y_true) == np.asarray(y_pred)))


def cohens_kappa(y_true: np.ndarray, y_pred: np.ndarray,
                 n_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes).astype(float)
    n = cm.sum()
    if n == 0:
        return 0.0
    p_observed = np.trace(cm) / n
    p_expected = float(np.sum(cm.sum(axis=1) * cm.sum(axis=0))) / n ** 2
    if p_expected >= 1.0:
        return 1.0
    return float((p_observed - p_expected) / (1.0 - p_expected))


def per_class_scores(cm: np.ndarray) -> list[dict[str, float]]:
    """Precision / recall / F1 per class from a confusion matrix."""
    scores = []
    for i in range(cm.shape[0]):
        tp = cm[i, i]
        precision = tp / cm[:, i].sum() if cm[:, i].sum() else 0.0
        recall = tp / cm[i, :].sum() if cm[i, :].sum() else 0.0
        f1 = (2 * precision * recall / (precision + recall)
              if precision + recall else 0.0)
        scores.append({"precision": float(precision),
                       "recall": float(recall), "f1": float(f1)})
    return scores


def macro_f1(cm: np.ndarray) -> float:
    return float(np.mean([s["f1"] for s in per_class_scores(cm)]))


def format_report(y_true, y_pred, stage_names) -> str:
    """Human-readable evaluation report (also used by the CLI)."""
    n = len(stage_names)
    cm = confusion_matrix(y_true, y_pred, n)
    scores = per_class_scores(cm)
    lines = [
        f"accuracy      : {accuracy(y_true, y_pred):.3f}",
        f"cohen's kappa : {cohens_kappa(y_true, y_pred, n):.3f}",
        f"macro F1      : {macro_f1(cm):.3f}",
        "",
        "per-stage precision / recall / F1:",
    ]
    for name, s in zip(stage_names, scores):
        lines.append(f"  {name:<5} {s['precision']:.3f} / "
                     f"{s['recall']:.3f} / {s['f1']:.3f}")
    lines += ["", "confusion matrix (rows=true, cols=predicted):",
              "        " + " ".join(f"{s:>5}" for s in stage_names)]
    for name, row in zip(stage_names, cm):
        lines.append(f"  {name:<5} " + " ".join(f"{v:5d}" for v in row))
    return "\n".join(lines)
