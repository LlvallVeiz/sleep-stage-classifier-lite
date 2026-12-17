"""Feature extraction from scratch: Welch PSD, bandpower, Hjorth parameters.

Only NumPy is used. Welch's method (overlapping Hann-windowed segments,
averaged periodograms) is implemented directly with ``np.fft.rfft`` so every
step is inspectable — no SciPy, no scikit-learn.
"""
from __future__ import annotations

import numpy as np

from .stages import BANDS, BAND_NAMES

FEATURE_NAMES = (
    [f"rel_{b}" for b in BAND_NAMES]          # relative bandpower (sums ~1)
    + [f"log_{b}" for b in BAND_NAMES]        # log absolute bandpower
    + ["log_total_power", "spectral_entropy", "log_rms",
       "hjorth_mobility", "hjorth_complexity", "zero_crossing_rate"]
)


def welch_psd(x: np.ndarray, fs: int, segment_seconds: float = 4.0,
              overlap: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Welch power spectral density estimate. Returns ``(freqs, psd)``."""
    x = np.asarray(x, dtype=float)
    seg = int(segment_seconds * fs)
    if len(x) < seg:
        raise ValueError("signal shorter than one Welch segment")
    step = max(1, int(seg * (1.0 - overlap)))
    window = np.hanning(seg)
    # Window power normalisation keeps PSD units ~ uV^2/Hz.
    scale = fs * np.sum(window ** 2)
    periodograms = []
    for start in range(0, len(x) - seg + 1, step):
        chunk = x[start:start + seg]
        chunk = chunk - chunk.mean()
        spectrum = np.fft.rfft(chunk * window)
        periodograms.append((np.abs(spectrum) ** 2) / scale)
    psd = np.mean(periodograms, axis=0)
    psd[1:-1] *= 2.0  # one-sided PSD
    return np.fft.rfftfreq(seg, d=1.0 / fs), psd


def bandpower(freqs: np.ndarray, psd: np.ndarray, lo: float, hi: float) -> float:
    """Integrate PSD over ``[lo, hi)`` Hz with the trapezoid rule."""
    mask = (freqs >= lo) & (freqs < hi)
    if mask.sum() < 2:
        return 0.0
    y, x = psd[mask], freqs[mask]
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


def spectral_entropy(freqs: np.ndarray, psd: np.ndarray,
                     lo: float = 0.5, hi: float = 30.0) -> float:
    """Normalised Shannon entropy of the PSD in [lo, hi) Hz, in [0, 1]."""
    mask = (freqs >= lo) & (freqs < hi)
    p = psd[mask]
    total = p.sum()
    if total <= 0:
        return 0.0
    p = p / total
    p = p[p > 0]
    return float(-np.sum(p * np.log(p)) / np.log(len(mask)))


def hjorth(x: np.ndarray) -> tuple[float, float]:
    """Hjorth mobility and complexity of a 1-D signal."""
    dx = np.diff(x)
    ddx = np.diff(dx)
    var_x, var_dx, var_ddx = np.var(x), np.var(dx), np.var(ddx)
    if var_x <= 0 or var_dx <= 0:
        return 0.0, 0.0
    mobility = float(np.sqrt(var_dx / var_x))
    complexity = float(np.sqrt(var_ddx / var_dx) / mobility) if mobility else 0.0
    return mobility, complexity


def extract_features(epoch: np.ndarray, fs: int = 100) -> np.ndarray:
    """Feature vector (len == len(FEATURE_NAMES)) for one 30 s epoch."""
    epoch = np.asarray(epoch, dtype=float)
    freqs, psd = welch_psd(epoch, fs)
    powers = np.array([bandpower(freqs, psd, *BANDS[b]) for b in BAND_NAMES])
    total = bandpower(freqs, psd, 0.5, 30.0) or 1e-12
    relative = powers / total
    mobility, complexity = hjorth(epoch)
    zcr = float(np.mean(np.diff(np.signbit(epoch))))
    return np.concatenate([
        relative,
        np.log(powers + 1e-9),
        [np.log(total), spectral_entropy(freqs, psd),
         np.log(np.sqrt(np.mean(epoch ** 2)) + 1e-9),
         mobility, complexity, zcr],
    ])


def extract_dataset(epochs: np.ndarray, fs: int = 100) -> np.ndarray:
    """Row-wise feature matrix for an array of epochs."""
    return np.vstack([extract_features(e, fs=fs) for e in epochs])
