"""Features that describe the shape of a gaze path."""

from __future__ import annotations

from src.contracts import FloatArray, GazeSegment


def split_into_segments(gaze: GazeSegment, segment_s: float) -> list[GazeSegment]:
    """Cut a gaze signal into consecutive segments of ``segment_s`` seconds."""
    raise NotImplementedError("Phase 2, M4")


def axis_correlation(xy: FloatArray) -> float:
    """Return Pearson's r between the horizontal and vertical components of a path (n, 2).

    The adaptive B-spline model uses it to choose a threshold without knowing the target.
    """
    raise NotImplementedError("Phase 2, M4")
