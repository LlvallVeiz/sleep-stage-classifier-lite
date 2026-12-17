import numpy as np
import pytest

from sleep_stage_classifier_lite.generator import generate_dataset, generate_epoch
from sleep_stage_classifier_lite.stages import STAGES


def test_epoch_shape_and_finite():
    x = generate_epoch("N2", rng=np.random.default_rng(0))
    assert x.shape == (3000,)  # 30 s at 100 Hz
    assert np.all(np.isfinite(x))


def test_unknown_stage_rejected():
    with pytest.raises(ValueError):
        generate_epoch("N4")


def test_n3_amplitude_exceeds_rem():
    rng = np.random.default_rng(1)
    n3 = np.mean([np.std(generate_epoch("N3", rng=rng)) for _ in range(8)])
    rem = np.mean([np.std(generate_epoch("REM", rng=rng)) for _ in range(8)])
    assert n3 > 2 * rem


def test_dataset_balanced_and_seeded():
    epochs, labels = generate_dataset(4, seed=3)
    assert epochs.shape == (20, 3000)
    assert [int(np.sum(labels == i)) for i in range(len(STAGES))] == [4] * 5
    epochs2, _ = generate_dataset(4, seed=3)
    assert np.allclose(epochs, epochs2)
