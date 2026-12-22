"""Deviation signals and their statistics.

The Kosch and Kalman models share these functions. Only the reference path differs:
the real target for Kosch, the filter's prediction for Kalman.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.contracts import FloatArray


def euclidean_distance(gaze_xy: FloatArray, reference_xy: FloatArray) -> FloatArray:
    """Return the distance between two paths at each sample: (n, 2), (n, 2) -> (n,)."""
    raise NotImplementedError("Phase 2, M2")


def moving_average(signal: FloatArray, window: int, stride: int = 1) -> FloatArray:
    """Smooth a signal of shape (n,) with a running mean.

    Args:
        signal: Input signal.
        window: Window length in samples. Compute it from seconds and the sampling rate:
            one second is 250 samples in the dataset but about 30 from a webcam.
        stride: Step between windows in samples.
    """
    raise NotImplementedError("Phase 2, M2")


def summary_statistics(signal: FloatArray, names: Sequence[str]) -> FloatArray:
    """Return the statistics listed in ``names`` (mean, std, iqr), in that order."""
    raise NotImplementedError("Phase 2, M3")
