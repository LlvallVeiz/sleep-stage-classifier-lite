"""Overnight hypnogram simulation with a Markov stage-transition model.

A first-order Markov chain over the five AASM stages produces a plausible
night: sleep onset Wake -> N1 -> N2 -> N3, then repeating ~90-minute cycles
through N2/N3/REM with brief awakenings. Transition probabilities are
teaching values chosen to yield realistic stage proportions (N2 largest,
N3 concentrated early, REM share growing toward morning is approximated by
a slow drift of the REM entry probability).
"""
from __future__ import annotations

import numpy as np

from .stages import STAGES

# Rows/cols follow STAGES order: Wake, N1, N2, N3, REM.
TRANSITIONS = np.array([
    [0.60, 0.34, 0.05, 0.00, 0.01],   # Wake
    [0.08, 0.35, 0.54, 0.01, 0.02],   # N1
    [0.015, 0.035, 0.83, 0.07, 0.05],   # N2
    [0.01, 0.01, 0.07, 0.90, 0.01],   # N3
    [0.03, 0.04, 0.08, 0.00, 0.85],   # REM
])


def simulate_night(hours: float = 8.0, seed: int = 7) -> np.ndarray:
    """Return stage indices for one night of 30 s epochs, starting awake."""
    if hours <= 0:
        raise ValueError("hours must be positive")
    rng = np.random.default_rng(seed)
    n_epochs = int(hours * 3600 / 30)
    stages = np.empty(n_epochs, dtype=int)
    current = 0  # Wake
    for i in range(n_epochs):
        stages[i] = current
        probs = TRANSITIONS[current].copy()
        # REM pressure grows across the night; N3 pressure fades.
        progress = i / max(n_epochs - 1, 1)
        if STAGES[current] == "N2":
            probs[4] += 0.06 * progress      # N2 -> REM more likely later
            probs[3] *= 1.0 - 0.6 * progress  # N2 -> N3 less likely later
            probs /= probs.sum()
        current = int(rng.choice(len(STAGES), p=probs))
    return stages


def stage_proportions(stages: np.ndarray) -> dict[str, float]:
    """Fraction of epochs in each stage."""
    return {name: float(np.mean(stages == i))
            for i, name in enumerate(STAGES)}


def sleep_efficiency(stages: np.ndarray) -> float:
    """Fraction of the recording spent asleep (not Wake)."""
    return float(np.mean(stages != 0))
