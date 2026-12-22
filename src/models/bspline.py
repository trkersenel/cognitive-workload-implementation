"""B-spline models: deviation from a smooth curve fitted to the gaze itself.

Each short segment is approximated by a cubic spline, separately for x(t) and y(t). Smooth pursuit
is reproduced almost perfectly, while saccades and jitter are too fast for the spline and remain as
deviation. The paper gives the spline degree only. These are assumptions:

* The spline is a least-squares fit with a few evenly spaced interior knots.
* The end knots are repeated ``degree + 1`` times (clamped), so the curve covers the whole segment
  without any condition on its derivatives.
* ``majority_vote``: a trial is HIGH when most of its segments are, as in the paper's application.
  A tie counts as LOW. The alternative ``mean_deviation`` compares the average segment deviation
  with the average threshold.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.interpolate import make_lsq_spline

from src.contracts import FloatArray, GazeSegment, WorkloadEstimate, WorkloadLevel
from src.features.gaze_features import euclidean_distance
from src.features.trajectory_features import axis_correlation, split_into_segments
from src.models.classifier import (
    WorkloadEstimator,
    classify_by_threshold,
    fit_threshold,
    normalize_gaze,
    select_adaptive_threshold,
    shape_from_correlation,
)


def fit_bspline(gaze: GazeSegment, degree: int, n_interior_knots: int) -> FloatArray:
    """Fit x(t) and y(t) separately and return the fitted path, shape (n, 2)."""
    n_coefficients = n_interior_knots + degree + 1
    if len(gaze) <= n_coefficients:
        raise ValueError(f"{len(gaze)} samples are too few for {n_coefficients} coefficients")
    if not np.all(np.isfinite(gaze.xy)):
        raise ValueError("The gaze contains NaN or infinite values")
    # Time runs from 0 to 1, which keeps the equations well conditioned.
    t = gaze.timestamps_s - gaze.timestamps_s[0]
    t = t / t[-1]
    interior = np.linspace(0, 1, n_interior_knots + 2)[1:-1]
    knots = np.concatenate([np.zeros(degree + 1), interior, np.ones(degree + 1)])
    # The columns of xy are independent least-squares problems with the same basis.
    return make_lsq_spline(t, gaze.xy, knots, k=degree)(t)


def spline_deviation(gaze: GazeSegment, fitted_xy: FloatArray) -> float:
    """Return the mean Euclidean distance between the gaze and its fitted path."""
    return float(euclidean_distance(gaze.xy, fitted_xy).mean())


class BSplineEstimator(WorkloadEstimator):
    """Spline deviation compared with one fixed threshold.

    Features are one row per segment: the deviation and the correlation between the axes of the
    fitted curve. ``bspline.threshold_source`` decides where thresholds come from: ``published``
    uses the configured values and learns nothing, ``training`` fits them on the training fold.
    """

    name = "bspline"
    requires_target = False

    _fitted: dict[str, float] | None = None

    def extract_features(
        self,
        gaze: GazeSegment,
        target_xy: FloatArray | None = None,
        scale_xy: FloatArray | None = None,
    ) -> FloatArray:
        xy = normalize_gaze(
            gaze.xy,
            target_xy if scale_xy is None else scale_xy,
            self.config.get("bspline.normalization"),
            self.config.get("dataset.screen_size_px"),
        )
        normalized = GazeSegment(gaze.timestamps_s, xy, gaze.space)
        degree = self.config.get("bspline.degree")
        n_interior_knots = self.config.get("bspline.n_interior_knots")
        rows = []
        for segment in split_into_segments(normalized, self.config.get("bspline.segment_s")):
            fitted = fit_bspline(segment, degree, n_interior_knots)
            rows.append((spline_deviation(segment, fitted), axis_correlation(fitted)))
        if not rows:
            raise ValueError("The gaze is shorter than one segment")
        return np.array(rows)

    def fit_features(
        self, features: Sequence[FloatArray], labels: Sequence[WorkloadLevel]
    ) -> None:
        source = self.config.get("bspline.threshold_source")
        if source == "published":
            self._fitted = None
        elif source == "training":
            rows = np.concatenate(features)
            repeated = np.repeat(np.asarray(labels, dtype=int), [len(f) for f in features])
            self._fitted = self._fit_thresholds(rows, repeated)
        else:
            raise ValueError(f"Unknown threshold source '{source}'")

    def predict_features(self, features: FloatArray) -> WorkloadEstimate:
        thresholds = [self._threshold(correlation) for correlation in features[:, 1]]
        aggregation = self.config.get("bspline.trial_aggregation")
        if aggregation == "majority_vote":
            votes = [classify_by_threshold(d, t) for d, t in zip(features[:, 0], thresholds)]
            score = float(np.mean(votes)) - 0.5
        elif aggregation == "mean_deviation":
            score = float(np.mean(features[:, 0] - thresholds))
        else:
            raise ValueError(f"Unknown trial aggregation '{aggregation}'")
        return WorkloadEstimate(WorkloadLevel(int(score > 0)), score)

    def _threshold(self, correlation: float) -> float:
        """Return the threshold for one segment."""
        if self._fitted is not None:
            return self._fitted["all"]
        return self.config.get("bspline.threshold")

    def _fit_thresholds(self, rows: FloatArray, labels: FloatArray) -> dict[str, float]:
        return {"all": fit_threshold(rows[:, 0], labels)}


class AdaptiveBSplineEstimator(BSplineEstimator):
    """Spline deviation compared with a threshold chosen from the axis correlation."""

    name = "bspline_adaptive"

    def _threshold(self, correlation: float) -> float:
        thresholds = self._fitted or self.config.get("bspline.adaptive.thresholds")
        return select_adaptive_threshold(self._r(correlation), thresholds, self._ranges)

    def _fit_thresholds(self, rows: FloatArray, labels: FloatArray) -> dict[str, float]:
        """Fit one threshold per shape. A shape without both classes uses the common threshold."""
        shapes = np.array([shape_from_correlation(self._r(r), self._ranges) for r in rows[:, 1]])
        common = fit_threshold(rows[:, 0], labels)
        fitted = {}
        for shape in self._ranges:
            chosen = shapes == shape
            usable = len(set(labels[chosen])) == 2
            fitted[shape] = fit_threshold(rows[chosen, 0], labels[chosen]) if usable else common
        return fitted

    @property
    def _ranges(self) -> dict[str, Sequence[float]]:
        return self.config.get("bspline.adaptive.correlation_ranges")

    def _r(self, correlation: float) -> float:
        absolute = self.config.get("bspline.adaptive.absolute_correlation")
        return abs(correlation) if absolute else correlation
