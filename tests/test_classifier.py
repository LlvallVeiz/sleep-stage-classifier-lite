import numpy as np

from sleep_stage_classifier_lite.classifier import SoftmaxRegression, stratified_split


def _blobs(seed=0):
    rng = np.random.default_rng(seed)
    X = np.vstack([rng.normal(loc=c, scale=0.5, size=(40, 3))
                   for c in (-3, 0, 3)])
    y = np.repeat([0, 1, 2], 40)
    return X, y


def test_softmax_learns_separable_blobs():
    X, y = _blobs()
    model = SoftmaxRegression(epochs=300).fit(X, y)
    assert np.mean(model.predict(X) == y) > 0.95
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_predict_proba_rows_sum_to_one():
    X, y = _blobs()
    probs = SoftmaxRegression(epochs=50).fit(X, y).predict_proba(X)
    assert probs.shape == (120, 3)
    assert np.allclose(probs.sum(axis=1), 1.0)


def test_stratified_split_preserves_classes():
    y = np.repeat([0, 1, 2], 50)
    train_idx, test_idx = stratified_split(y, 0.3, seed=1)
    assert len(train_idx) == 105 and len(test_idx) == 45
    assert set(train_idx).isdisjoint(test_idx)
    for cls in range(3):
        assert np.sum(y[test_idx] == cls) == 15
