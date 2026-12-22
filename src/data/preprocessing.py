"""Preprocessing steps: onset removal, lost samples, normalization, length alignment."""

from __future__ import annotations

from src.config import Config
from src.contracts import FloatArray, Trial


def discard_onset(trial: Trial, duration_s: float) -> Trial:
    """Remove the start of a trial, when participants are still searching for the target."""
    raise NotImplementedError("Phase 2, M1")


def handle_missing_samples(trial: Trial, method: str) -> Trial:
    """Treat samples lost to blinks or tracking failures, which are NaN in ``trial.gaze``."""
    raise NotImplementedError("Phase 2, M1: the procedure is not known yet")


def minmax_normalize(xy: FloatArray, reference_xy: FloatArray) -> FloatArray:
    """Scale a path of shape (n, 2) with the per-axis minimum and maximum of a reference path.

    The Kosch model uses the target as reference for both target and gaze, so gaze values may
    fall outside [0, 1]. The paper does not say what the target-free models use.
    """
    raise NotImplementedError("Phase 2, M2")


def align_length(signal: FloatArray, n_samples: int, method: str) -> FloatArray:
    """Bring a signal of shape (n,) to exactly ``n_samples`` values.

    Only the Kosch model needs this, because its SVM takes the whole signal as input.
    """
    raise NotImplementedError("Phase 2, M1: the procedure is not known yet")


def preprocess(trials: list[Trial], config: Config) -> list[Trial]:
    """Remove onsets and treat lost samples, as set in ``preprocessing.*``.

    Normalization is not done here, because it differs between models.
    """
    raise NotImplementedError("Phase 2, M1")
