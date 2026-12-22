"""Features that describe the shape of a gaze path."""

from __future__ import annotations

import numpy as np

from src.contracts import FloatArray, GazeSegment


def split_into_segments(gaze: GazeSegment, segment_s: float) -> list[GazeSegment]:
    """Cut a gaze signal into consecutive segments of ``segment_s`` seconds.

    Segments do not overlap. An incomplete one at the end is dropped, so that all segments of a
    recording are comparable.
    """
    if segment_s <= 0:
        raise ValueError("segment_s must be positive")
    times = gaze.timestamps_s
    step = float(np.median(np.diff(times)))
    # The small tolerance keeps samples that lie on a boundary, up to rounding, together.
    index = np.floor((times - times[0]) / segment_s + 1e-6).astype(int)
    segments = []
    for number in range(index[-1] + 1):
        rows = np.flatnonzero(index == number)
        complete = times[-1] + step >= times[0] + (number + 1) * segment_s - step / 2
        if len(rows) and complete:
            piece = slice(rows[0], rows[-1] + 1)
            segments.append(GazeSegment(times[piece], gaze.xy[piece], gaze.space))
    return segments


def axis_correlation(xy: FloatArray) -> float:
    """Return Pearson's r between the horizontal and vertical components of a path (n, 2).

    The adaptive B-spline model uses it to choose a threshold without knowing the target. A path
    along one axis has no defined correlation. It returns 0, which the paper's rule reads as
    "orthogonal", the shape of a straight edge.
    """
    centered = xy - xy.mean(axis=0)
    spread = np.sqrt((centered**2).sum(axis=0))
    if np.any(spread <= 1e-12 * np.maximum(1.0, np.abs(xy).max(axis=0))):
        return 0.0
    r = float((centered[:, 0] / spread[0]) @ (centered[:, 1] / spread[1]))
    return min(1.0, max(-1.0, r))
