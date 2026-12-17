"""sleep-stage-classifier-lite: AASM sleep staging from scratch.

Synthetic single-channel EEG, Welch bandpower features, and a softmax
regression classifier implemented with NumPy only. Educational project —
the data are simulated and this is not a medical device.
"""
from .classifier import SoftmaxRegression, stratified_split
from .features import FEATURE_NAMES, extract_dataset, extract_features, welch_psd
from .generator import generate_dataset, generate_epoch
from .hypnogram import simulate_night, sleep_efficiency, stage_proportions
from .metrics import accuracy, cohens_kappa, confusion_matrix
from .stages import BANDS, STAGES

__version__ = "0.1.0"
__all__ = [
    "BANDS", "FEATURE_NAMES", "STAGES", "SoftmaxRegression", "accuracy",
    "cohens_kappa", "confusion_matrix", "extract_dataset",
    "extract_features", "generate_dataset", "generate_epoch",
    "simulate_night", "sleep_efficiency", "stage_proportions",
    "stratified_split", "welch_psd",
]
