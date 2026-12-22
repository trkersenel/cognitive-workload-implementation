"""Kalman filter model: the filter's prediction replaces the unknown target path."""

from __future__ import annotations

from collections.abc import Sequence

from src.contracts import FloatArray, GazeSegment, WorkloadEstimate, WorkloadLevel
from src.models.classifier import WorkloadEstimator


class GazeKalmanFilter:
    """Tracks gaze and provides a virtual reference path.

    Args:
        state_model: Motion model of the state. The paper does not name it.
        process_noise: Process noise parameter. Not given in the paper.
        measurement_noise: Measurement noise parameter. Not given in the paper.
    """

    def __init__(self, state_model: str, process_noise: float, measurement_noise: float) -> None:
        self.state_model = state_model
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def reference_path(self, gaze: GazeSegment) -> FloatArray:
        """Return the predicted position for each gaze sample, shape (n, 2).

        Time steps come from the timestamps, because webcam frames are not evenly spaced.
        """
        raise NotImplementedError("Phase 2, M3")


class KalmanEstimator(WorkloadEstimator):
    """Gaze-to-prediction distance -> mean, std, iqr -> SMOTE (training only) -> SVM."""

    name = "kalman"
    requires_target = False

    def extract_features(
        self, gaze: GazeSegment, target_xy: FloatArray | None = None
    ) -> FloatArray:
        raise NotImplementedError("Phase 2, M3")

    def fit_features(
        self, features: Sequence[FloatArray], labels: Sequence[WorkloadLevel]
    ) -> None:
        raise NotImplementedError("Phase 2, M3")

    def predict_features(self, features: FloatArray) -> WorkloadEstimate:
        raise NotImplementedError("Phase 2, M3")
