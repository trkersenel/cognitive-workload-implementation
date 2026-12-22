"""Gaze estimation from camera frames.

The result is an approximation from an RGB image. It is not equivalent to the 250 Hz infrared
eye tracker behind the dataset.
"""

from __future__ import annotations

from typing import Protocol

from src.contracts import GazeSample
from src.eye_tracking.webcam import Frame


class GazeEstimator(Protocol):
    """Anything that turns a camera frame into a gaze sample."""

    def estimate(self, frame: Frame) -> GazeSample | None:
        """Return gaze in camera pixels, or None when no face is found."""
        ...


class GazetimationEstimator:
    """Adapter for the ``gazetimation`` library, which the paper uses.

    The library's own ``run()`` opens the camera and a window itself, so the adapter must call
    its per-frame function instead.
    """

    def estimate(self, frame: Frame) -> GazeSample | None:
        raise NotImplementedError("Phase 2, M5")
