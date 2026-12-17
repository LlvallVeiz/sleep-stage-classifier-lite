import numpy as np

from sleep_stage_classifier_lite.hypnogram import (
    TRANSITIONS, simulate_night, sleep_efficiency, stage_proportions)


def test_transition_rows_sum_to_one():
    assert np.allclose(TRANSITIONS.sum(axis=1), 1.0)


def test_night_length_and_start():
    stages = simulate_night(hours=8, seed=7)
    assert len(stages) == 960
    assert stages[0] == 0  # starts awake


def test_stage_proportions_plausible():
    props = stage_proportions(simulate_night(hours=8, seed=7))
    assert abs(sum(props.values()) - 1.0) < 1e-9
    assert props["N2"] == max(props.values())  # N2 is the largest share
    assert 0.8 < sleep_efficiency(simulate_night(hours=8, seed=7)) <= 1.0
