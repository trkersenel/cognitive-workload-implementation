"""Preprocessing shared by all models: onset removal, lost samples, normalization, length."""

from __future__ import annotations

from src.config import Config
from src.contracts import FloatArray, Trial


def discard_onset(trial: Trial, duration_s: float) -> Trial:
    """Remove the start of a trial, when participants are still searching for the target."""
    raise NotImplementedError("Phase 2, M1")


def handle_missing_samples(trial: Trial, method: str) -> Trial:
    """Treat samples lost to blinks or tracking failures, which are NaN in ``trial.gaze``."""
    raise NotImplementedError("Phase 2, M1: the procedure is not known yet")


def normalize_coordinates(trial: Trial, method: str) -> Trial:
    """Convert gaze and target from screen pixels to normalized coordinates."""
    raise NotImplementedError("Phase 2, M1: the formula is not known yet")


def align_length(signal: FloatArray, n_samples: int, method: str) -> FloatArray:
    """Bring a signal of shape (n,) to exactly ``n_samples`` values.

    Only the Kosch model needs this, because its SVM takes the whole signal as input.
    """
    raise NotImplementedError("Phase 2, M1: the procedure is not known yet")


def preprocess(trials: list[Trial], config: Config) -> list[Trial]:
    """Remove onsets, treat lost samples and normalize, as set in ``preprocessing.*``."""
    raise NotImplementedError("Phase 2, M1")
