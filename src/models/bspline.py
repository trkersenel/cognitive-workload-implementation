"""B-spline models: deviation from a smooth curve fitted to the gaze itself."""

from __future__ import annotations

from collections.abc import Sequence

from src.contracts import FloatArray, GazeSegment, WorkloadEstimate, WorkloadLevel
from src.models.classifier import WorkloadEstimator


def fit_bspline(
    gaze: GazeSegment, degree: int, n_interior_knots: int, smoothing_factor: float
) -> FloatArray:
    """Fit x(t) and y(t) separately and return the fitted path, shape (n, 2)."""
    raise NotImplementedError("Phase 2, M4: the paper gives no knots or smoothing")


def spline_deviation(gaze: GazeSegment, fitted_xy: FloatArray) -> float:
    """Return the mean Euclidean distance between the gaze and its fitted path."""
    raise NotImplementedError("Phase 2, M4")


class BSplineEstimator(WorkloadEstimator):
    """Spline deviation compared with one fixed threshold."""

    name = "bspline"
    requires_target = False

    def extract_features(
        self, gaze: GazeSegment, target_xy: FloatArray | None = None
    ) -> FloatArray:
        raise NotImplementedError("Phase 2, M4")

    def fit_features(
        self, features: Sequence[FloatArray], labels: Sequence[WorkloadLevel]
    ) -> None:
        raise NotImplementedError("Phase 2, M4")

    def predict_features(self, features: FloatArray) -> WorkloadEstimate:
        raise NotImplementedError("Phase 2, M4")


class AdaptiveBSplineEstimator(BSplineEstimator):
    """Spline deviation compared with a threshold chosen from the axis correlation."""

    name = "bspline_adaptive"
