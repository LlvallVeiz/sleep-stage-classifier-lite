import numpy as np

from sleep_stage_classifier_lite.metrics import (
    accuracy, cohens_kappa, confusion_matrix, macro_f1, per_class_scores)


def test_perfect_prediction():
    y = np.array([0, 1, 2, 2, 1, 0])
    assert accuracy(y, y) == 1.0
    assert cohens_kappa(y, y, 3) == 1.0
    assert macro_f1(confusion_matrix(y, y, 3)) == 1.0


def test_confusion_matrix_counts():
    cm = confusion_matrix(np.array([0, 0, 1]), np.array([0, 1, 1]), 2)
    assert cm.tolist() == [[1, 1], [0, 1]]


def test_kappa_below_accuracy_when_chance_agreement_high():
    y_true = np.array([0] * 90 + [1] * 10)
    y_pred = np.array([0] * 100)  # always majority class
    assert accuracy(y_true, y_pred) == 0.9
    assert cohens_kappa(y_true, y_pred, 2) == 0.0


def test_per_class_scores():
    cm = np.array([[8, 2], [1, 9]])
    scores = per_class_scores(cm)
    assert scores[0]["recall"] == 0.8
    assert abs(scores[1]["precision"] - 9 / 11) < 1e-9
