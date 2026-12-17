"""Multinomial logistic (softmax) regression trained from scratch.

Full-batch gradient descent with L2 regularisation and feature
standardisation fitted on the training split only. No scikit-learn: the
softmax, cross-entropy gradient, and stratified split are all written out.
"""
from __future__ import annotations

import numpy as np


def stratified_split(y: np.ndarray, test_fraction: float = 0.3,
                     seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Stratified train/test index split, implemented from scratch."""
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be in (0, 1)")
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        n_test = max(1, int(round(len(idx) * test_fraction)))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return np.array(sorted(train_idx)), np.array(sorted(test_idx))


class SoftmaxRegression:
    """Softmax regression: P(y=k|x) = softmax(W x + b), trained by GD."""

    def __init__(self, learning_rate: float = 0.5, epochs: int = 600,
                 l2: float = 1e-3, seed: int = 42) -> None:
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.l2 = l2
        self.seed = seed
        self.loss_history_: list[float] = []

    # -- internals ---------------------------------------------------------
    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        shifted = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(shifted)
        return exp / exp.sum(axis=1, keepdims=True)

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    # -- public API --------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SoftmaxRegression":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.classes_ = np.unique(y)
        class_to_col = {c: i for i, c in enumerate(self.classes_)}
        y_col = np.array([class_to_col[v] for v in y])
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ == 0] = 1.0
        Xs = self._standardise(X)
        n, d = Xs.shape
        k = len(self.classes_)
        rng = np.random.default_rng(self.seed)
        self.W_ = rng.normal(0.0, 0.01, size=(d, k))
        self.b_ = np.zeros(k)
        one_hot = np.eye(k)[y_col]
        self.loss_history_ = []
        for _ in range(self.epochs):
            probs = self._softmax(Xs @ self.W_ + self.b_)
            # Cross-entropy + L2 penalty.
            loss = -np.mean(np.log(probs[np.arange(n), y_col] + 1e-12))
            loss += 0.5 * self.l2 * np.sum(self.W_ ** 2)
            self.loss_history_.append(float(loss))
            grad = (probs - one_hot) / n
            grad_W = Xs.T @ grad + self.l2 * self.W_
            grad_b = grad.sum(axis=0)
            self.W_ -= self.learning_rate * grad_W
            self.b_ -= self.learning_rate * grad_b
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xs = self._standardise(np.asarray(X, dtype=float))
        return self._softmax(Xs @ self.W_ + self.b_)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]
