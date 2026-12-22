"""Mapping from camera coordinates to normalized screen coordinates.

``gazetimation`` returns points in the camera image, while the dataset uses screen positions.
No excerpt of the paper describes a calibration, so this stage is a requirement of this project.
"""

from __future__ import annotations

from src.contracts import FloatArray, GazeSample


class ScreenCalibration:
    """Learns the mapping while the user looks at known screen points."""

    def fit(self, camera_xy: FloatArray, screen_xy: FloatArray) -> None:
        """Learn from matching points, both of shape (n, 2)."""
        raise NotImplementedError("Phase 2, M5")

    def transform(self, sample: GazeSample) -> GazeSample:
        """Convert a sample from camera pixels to normalized screen coordinates."""
        raise NotImplementedError("Phase 2, M5")
