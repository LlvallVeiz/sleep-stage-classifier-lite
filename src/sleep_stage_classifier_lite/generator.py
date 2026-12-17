"""Synthetic single-channel EEG epoch generator (educational, not clinical).

Each 30-second epoch is synthesised in the frequency domain: a smooth
amplitude spectrum built from Gaussian bumps at the five EEG bands, weighted
per sleep stage, combined with random phase and inverse-FFT'd to the time
domain. N2 epochs additionally receive a few amplitude-modulated 13 Hz
spindle bursts; N3 gets a stronger slow-wave envelope. Per-epoch log-normal
jitter on the band weights keeps epochs of one stage from being identical,
which is what makes the classification task non-trivial.
"""
from __future__ import annotations

import numpy as np

from .stages import BANDS, PROFILES, STAGES

DEFAULT_FS = 100          # Hz
EPOCH_SECONDS = 30        # AASM scoring epoch


def _spectrum(freqs: np.ndarray, weights: dict[str, float]) -> np.ndarray:
    """Smooth amplitude spectrum: one Gaussian bump per EEG band."""
    amp = np.full_like(freqs, 0.02)  # small broadband floor
    for band, (lo, hi) in BANDS.items():
        centre = 0.5 * (lo + hi)
        width = max((hi - lo) / 2.5, 0.6)
        amp += weights[band] * np.exp(-0.5 * ((freqs - centre) / width) ** 2)
    # Gentle 1/f-style roll-off so high frequencies do not dominate.
    amp /= np.sqrt(1.0 + freqs / 6.0)
    amp[freqs < 0.3] = 0.0
    amp[freqs > 45.0] = 0.0
    return amp


def _add_spindles(x: np.ndarray, fs: int, rng: np.random.Generator) -> np.ndarray:
    """Add 2-5 waxing/waning ~13 Hz spindle bursts (N2 hallmark)."""
    t = np.arange(len(x)) / fs
    for _ in range(int(rng.integers(2, 6))):
        start = rng.uniform(1.0, EPOCH_SECONDS - 2.0)
        dur = rng.uniform(0.6, 1.4)
        mask = (t >= start) & (t <= start + dur)
        if not mask.any():
            continue
        envelope = np.sin(np.pi * (t[mask] - start) / dur) ** 2
        x[mask] += 14.0 * envelope * np.sin(2 * np.pi * 13.0 * t[mask])
    return x


def generate_epoch(stage: str, fs: int = DEFAULT_FS,
                   rng: np.random.Generator | None = None) -> np.ndarray:
    """Return one synthetic 30 s EEG epoch in microvolts for ``stage``."""
    if stage not in PROFILES:
        raise ValueError(f"unknown stage {stage!r}; expected one of {STAGES}")
    rng = rng or np.random.default_rng()
    profile = PROFILES[stage]
    n = fs * EPOCH_SECONDS
    freqs = np.fft.rfftfreq(n, d=1.0 / fs)
    # Per-epoch jitter: each band weight varies log-normally (sigma=0.35).
    weights = {b: w * float(np.exp(rng.normal(0.0, 0.35)))
               for b, w in profile.band_weights.items()}
    amp = _spectrum(freqs, weights)
    phase = rng.uniform(0.0, 2 * np.pi, size=len(freqs))
    spectrum = amp * np.exp(1j * phase)
    x = np.fft.irfft(spectrum, n=n)
    if stage == "N2":
        x = _add_spindles(x, fs, rng)
    # Scale to the stage RMS (also jittered) in microvolts.
    rms = np.sqrt(np.mean(x ** 2)) or 1.0
    target = profile.rms_uv * float(np.exp(rng.normal(0.0, 0.18)))
    return x / rms * target


def generate_dataset(epochs_per_stage: int = 120, fs: int = DEFAULT_FS,
                     seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Balanced synthetic dataset: ``(epochs, labels)``.

    epochs: float array ``(n_epochs, fs*30)`` in microvolts.
    labels: int array of stage indices into ``stages.STAGES``.
    """
    if epochs_per_stage < 2:
        raise ValueError("epochs_per_stage must be >= 2")
    rng = np.random.default_rng(seed)
    epochs, labels = [], []
    for idx, stage in enumerate(STAGES):
        for _ in range(epochs_per_stage):
            epochs.append(generate_epoch(stage, fs=fs, rng=rng))
            labels.append(idx)
    return np.asarray(epochs), np.asarray(labels)
