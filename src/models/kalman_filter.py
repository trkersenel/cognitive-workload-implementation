"""Kalman filter model: the filter's prediction replaces the unknown target path.

Each axis is tracked by its own filter with the same settings:

* State: ``s = [position, velocity]``
* Transition over ``dt``: ``F = [[1, dt], [0, 1]]``
* Observation: ``H = [1, 0]``, only the position is measured
* Process noise, white-noise acceleration of amplitude ``q``:
  ``Q = q^2 [[dt^3/3, dt^2/2], [dt^2/2, dt]]``
* Measurement noise with standard deviation ``r``: ``R = r^2``

The paper only says "Kalman filter". The state model and both noise values are assumptions.
"""

from __future__ import annotations

import numpy as np
from imblearn.pipeline import Pipeline

from src.contracts import FloatArray, GazeSegment
from src.features.gaze_features import euclidean_distance, moving_average, summary_statistics
from src.models.classifier import SvmEstimator, build_svm, normalize_gaze

STATE_MODELS = ("constant_velocity", "constant_position")
# Uncertainty of the unknown starting velocity, in units per second. Pursuit targets move at 0.3
# to 1.3 units per second, and the filter forgets this value within a few samples.
INITIAL_VELOCITY_STD = 1.0


class GazeKalmanFilter:
    """Tracks gaze and provides a virtual reference path.

    Args:
        state_model: ``constant_velocity`` as described above. ``constant_position`` fixes the
            velocity at zero, so that the position follows a random walk.
        process_noise: ``q``, how strongly the motion may change. In units/s^1.5 for
            ``constant_velocity`` and units/s^0.5 for ``constant_position``.
        measurement_noise: ``r``, standard deviation of the tracker noise in units.
    """

    def __init__(self, state_model: str, process_noise: float, measurement_noise: float) -> None:
        if state_model not in STATE_MODELS:
            raise ValueError(f"Unknown state model '{state_model}'")
        if process_noise <= 0 or measurement_noise <= 0:
            raise ValueError("Noise values must be positive")
        self.state_model = state_model
        self.process_noise = process_noise
        self.measurement_noise = measurement_noise

    def reference_path(self, gaze: GazeSegment) -> FloatArray:
        """Return the predicted position for each gaze sample, shape (n, 2).

        Row i is predicted from the samples before i only. Row 0 has no past and equals the
        measurement. Time steps come from the timestamps, because webcam frames are not evenly
        spaced.
        """
        if not np.all(np.isfinite(gaze.xy)):
            raise ValueError("The gaze contains NaN or infinite values")
        moving = self.state_model == "constant_velocity"
        q, r = self.process_noise**2, self.measurement_noise**2
        x, y = gaze.xy[0].tolist()
        vx = vy = 0.0
        # Covariance of [position, velocity]. It is the same for both axes.
        p00, p01, p11 = r, 0.0, INITIAL_VELOCITY_STD**2 if moving else 0.0
        predicted = [(x, y)]
        # Plain floats: for 2x2 systems they are much faster than NumPy calls in a loop.
        steps = np.diff(gaze.timestamps_s).tolist()
        for dt, (measured_x, measured_y) in zip(steps, gaze.xy[1:].tolist()):
            x += dt * vx
            y += dt * vy
            p00 += dt * (2 * p01 + dt * p11)
            p01 += dt * p11
            if moving:
                p00 += q * dt**3 / 3
                p01 += q * dt**2 / 2
                p11 += q * dt
            else:
                p00 += q * dt
            predicted.append((x, y))

            gain, velocity_gain = p00 / (p00 + r), p01 / (p00 + r)
            error_x, error_y = measured_x - x, measured_y - y
            x += gain * error_x
            y += gain * error_y
            vx += velocity_gain * error_x
            vy += velocity_gain * error_y
            p11 -= velocity_gain * p01
            p01 *= 1 - gain
            p00 *= 1 - gain
        return np.array(predicted)


class KalmanEstimator(SvmEstimator):
    """Gaze-to-prediction distance -> mean, std, iqr -> SMOTE (training only) -> SVM."""

    name = "kalman"
    requires_target = False

    def extract_features(
        self,
        gaze: GazeSegment,
        target_xy: FloatArray | None = None,
        scale_xy: FloatArray | None = None,
    ) -> FloatArray:
        xy = normalize_gaze(
            gaze.xy,
            target_xy if scale_xy is None else scale_xy,
            self.config.get("kalman.normalization"),
            self.config.get("dataset.screen_size_px"),
        )
        normalized = GazeSegment(gaze.timestamps_s, xy, gaze.space)
        kalman = GazeKalmanFilter(
            self.config.get("kalman.state_model"),
            self.config.get("kalman.process_noise"),
            self.config.get("kalman.measurement_noise"),
        )
        distance = euclidean_distance(xy, kalman.reference_path(normalized))
        if self.config.get("kalman.smooth_distance"):
            step_s = float(np.median(np.diff(gaze.timestamps_s)))
            window_s = self.config.get("preprocessing.moving_average_window_s")
            distance = moving_average(distance, max(1, round(window_s / step_s)))
        return summary_statistics(distance, self.config.get("kalman.statistics"))

    def _new_svm(self) -> Pipeline:
        return build_svm(
            self.config.get("kalman.svm_kernel"),
            self.config.get("kalman.svm_c"),
            self.config.get("kalman.standardize"),
            self.config.get("random_seed"),
            self.config.get("kalman.smote_neighbors"),
        )
