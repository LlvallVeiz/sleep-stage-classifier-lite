"""AASM sleep-stage definitions and synthetic EEG spectral profiles.

Band weights are *relative teaching profiles*, not clinical norms. They encode
the textbook picture: Wake is alpha/beta rich, N1 shifts to theta, N2 adds
sigma (sleep-spindle band), N3 is dominated by high-amplitude delta, and REM
returns to a low-amplitude mixed theta/beta pattern.
"""
from __future__ import annotations

from dataclasses import dataclass

STAGES = ("Wake", "N1", "N2", "N3", "REM")
STAGE_INDEX = {name: i for i, name in enumerate(STAGES)}

# (low_hz, high_hz) — sigma intentionally overlaps alpha/beta edges, as in
# the sleep literature where spindles sit around 12-14 Hz.
BANDS = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "sigma": (12.0, 16.0),
    "beta": (13.0, 30.0),
}
BAND_NAMES = tuple(BANDS)


@dataclass(frozen=True)
class StageProfile:
    name: str
    band_weights: dict[str, float]  # relative spectral weight per band
    rms_uv: float                   # target RMS amplitude in microvolts
    description: str


PROFILES: dict[str, StageProfile] = {
    "Wake": StageProfile(
        "Wake",
        {"delta": 0.20, "theta": 0.40, "alpha": 1.00, "sigma": 0.10, "beta": 0.70},
        18.0,
        "Eyes-closed alpha rhythm plus beta; low delta.",
    ),
    "N1": StageProfile(
        "N1",
        {"delta": 0.40, "theta": 1.00, "alpha": 0.35, "sigma": 0.10, "beta": 0.30},
        14.0,
        "Alpha drops out, low-amplitude mixed theta dominates.",
    ),
    "N2": StageProfile(
        "N2",
        {"delta": 0.60, "theta": 0.70, "alpha": 0.20, "sigma": 1.00, "beta": 0.25},
        20.0,
        "Theta background with sigma-band sleep spindles and K-complexes.",
    ),
    "N3": StageProfile(
        "N3",
        {"delta": 1.70, "theta": 0.35, "alpha": 0.08, "sigma": 0.05, "beta": 0.10},
        45.0,
        "Slow-wave sleep: high-amplitude delta dominates the epoch.",
    ),
    "REM": StageProfile(
        "REM",
        {"delta": 0.25, "theta": 0.90, "alpha": 0.30, "sigma": 0.08, "beta": 0.55},
        12.0,
        "Low-amplitude mixed frequency, sawtooth-like theta plus beta.",
    ),
}
