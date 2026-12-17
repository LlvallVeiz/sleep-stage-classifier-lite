import numpy as np

from sleep_stage_classifier_lite.features import (
    FEATURE_NAMES, bandpower, extract_features, spectral_entropy, welch_psd)
from sleep_stage_classifier_lite.generator import generate_epoch


def test_welch_psd_peaks_at_signal_frequency():
    fs = 100
    t = np.arange(30 * fs) / fs
    x = np.sin(2 * np.pi * 10 * t)
    freqs, psd = welch_psd(x, fs)
    assert freqs[np.argmax(psd)] == 10.0
    assert bandpower(freqs, psd, 8, 13) > bandpower(freqs, psd, 0.5, 4)


def test_feature_vector_length_and_finite():
    feats = extract_features(generate_epoch("Wake", rng=np.random.default_rng(0)))
    assert len(feats) == len(FEATURE_NAMES) == 16
    assert np.all(np.isfinite(feats))


def test_relative_bandpower_ordering_matches_stage():
    # N3 should be delta-dominant; Wake alpha should beat Wake delta.
    rng = np.random.default_rng(2)
    n3 = np.mean([extract_features(generate_epoch("N3", rng=rng))[:5]
                  for _ in range(6)], axis=0)
    wake = np.mean([extract_features(generate_epoch("Wake", rng=rng))[:5]
                    for _ in range(6)], axis=0)
    assert n3[0] > 0.5            # rel_delta
    assert wake[2] > wake[0]      # rel_alpha > rel_delta


def test_spectral_entropy_bounds():
    freqs, psd = welch_psd(np.random.default_rng(0).normal(size=3000), 100)
    assert 0.0 <= spectral_entropy(freqs, psd) <= 1.0
