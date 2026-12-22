"""Deviation signals and their statistics.

The Kosch and Kalman models share these functions. Only the reference path differs:
the real target for Kosch, the filter's prediction for Kalman.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from src.contracts import FloatArray

STATISTICS = {
    "mean": np.mean,
    "std": np.std,
    "iqr": lambda signal: np.subtract(*np.percentile(signal, [75, 25])),
}


def euclidean_distance(gaze_xy: FloatArray, reference_xy: FloatArray) -> FloatArray:
    """Return the distance between two paths at each sample: (n, 2), (n, 2) -> (n,)."""
    if gaze_xy.shape != reference_xy.shape or gaze_xy.ndim != 2 or gaze_xy.shape[1] != 2:
        raise ValueError(f"Expected two (n, 2) paths, got {gaze_xy.shape} and {reference_xy.shape}")
    return np.linalg.norm(gaze_xy - reference_xy, axis=1)


def moving_average(
    signal: FloatArray, window: int, stride: int = 1, edges: str = "partial"
) -> FloatArray:
    """Smooth a signal of shape (n,) with a running mean.

    Args:
        signal: Input signal without NaN.
        window: Window length in samples. Compute it from seconds and the sampling rate:
            one second is 250 samples in the dataset but about 30 from a webcam.
        stride: Step between windows in samples.
        edges: What happens where the window is incomplete. ``partial`` is a trailing window that
            averages the samples available so far. ``zero_padded`` is a centered window that
            treats missing samples as 0, like ``numpy.convolve(mode="same")``. Both keep the
            length, which the paper's 6000 values per trial require. ``drop`` keeps complete
            windows only and returns ``window - 1`` values less.
    """
    if window < 1 or stride < 1:
        raise ValueError("window and stride must be at least 1")
    if not np.all(np.isfinite(signal)):
        raise ValueError("The signal contains NaN or infinite values")
    total = np.concatenate([[0.0], np.cumsum(signal)])
    if edges == "zero_padded":
        end = np.arange(len(signal)) + (window - 1) // 2 + 1
        start = np.maximum(end - window, 0)
        return ((total[np.minimum(end, len(signal))] - total[start]) / window)[::stride]
    end = np.arange(1, len(signal) + 1)
    if edges == "drop":
        end = end[window - 1 :]
    elif edges != "partial":
        raise ValueError(f"Unknown edge handling '{edges}'")
    start = np.maximum(end - window, 0)
    return ((total[end] - total[start]) / (end - start))[::stride]


def summary_statistics(signal: FloatArray, names: Sequence[str]) -> FloatArray:
    """Return the statistics listed in ``names`` (mean, std, iqr), in that order."""
    unknown = set(names) - set(STATISTICS)
    if unknown:
        raise ValueError(f"Unknown statistics: {', '.join(sorted(unknown))}")
    if not np.all(np.isfinite(signal)):
        raise ValueError("The signal contains NaN or infinite values")
    return np.array([float(STATISTICS[name](signal)) for name in names])
