"""Extract signal features, fit sleep models and evaluate state predictions."""

from .model import SleepModel, decode, judge_alone, learn, majority_vote
from .signals import EEG_BANDS, band_power, remove_drift
from .stats import fdr, kappa, shift_test

__all__ = [
    "EEG_BANDS",
    "SleepModel",
    "band_power",
    "decode",
    "fdr",
    "judge_alone",
    "kappa",
    "learn",
    "majority_vote",
    "remove_drift",
    "shift_test",
]
