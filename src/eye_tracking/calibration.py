"""Mapping from camera coordinates to screen coordinates.

Three coordinate systems are involved (``CoordinateSpace``):

* ``CAMERA_MM`` or ``CAMERA_PX``: uncalibrated gaze, depending on the gaze calculation. x grows to the
  right of the image, which is the left side of the person, so the screen's x axis appears mirrored.
* ``NORMALIZED``: fractions of the screen, (0, 0) top left, (1, 1) bottom right.
* ``SCREEN_PX``: the pixels of the dataset's screen, obtained by multiplying with its size.

Neither gazetimation nor the paper offers a calibration. This one shows points at known positions and
fits a polynomial from uncalibrated gaze to ``NORMALIZED``. Its quality is measured on other points, which
the fit never sees.

A head never stays exactly where it was. ``correct_shift`` therefore moves the mapping with a single point,
shown again before the quality is measured and before each trial.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np

from src.contracts import (
    UNCALIBRATED_SPACES,
    CoordinateSpace,
    FaceMeasurement,
    FloatArray,
    GazeSample,
)
from src.eye_tracking.gaze_estimation import RestingMouth
from src.eye_tracking.head_position import HeadPlace

DEGREES = (1, 2)  # affine (3 coefficients per axis) and quadratic (6)


class CalibrationError(ValueError):
    """The recorded samples do not allow a usable calibration."""


@dataclass(frozen=True, eq=False)
class CalibrationPoint:
    """Gaze recorded while the person looked at one known position.

    Attributes:
        screen_xy: The position as screen fractions.
        camera_xy: Valid uncalibrated gaze samples, shape (n, 2).
    """

    screen_xy: tuple[float, float]
    camera_xy: FloatArray


@dataclass(frozen=True)
class CalibrationQuality:
    """Errors on the validation points, as fractions of the screen width.

    Attributes:
        accuracy: Mean distance between the shown point and the average gaze at it.
        precision: Spread of the gaze around its own average, standard deviation per axis.
        sample_noise: The part of the spread that changes from frame to frame, standard deviation per
            axis. It is smaller than ``precision`` when the gaze drifts slowly.
        accuracy_mm: ``accuracy`` on the screen in millimetres.
        accuracy_deg: ``accuracy`` as visual angle at the assumed viewing distance.
        n_points: Number of validation points.
    """

    accuracy: float
    precision: float
    sample_noise: float
    accuracy_mm: float
    accuracy_deg: float
    n_points: int


def _terms(scaled_xy: FloatArray, degree: int) -> FloatArray:
    x, y = scaled_xy[:, 0], scaled_xy[:, 1]
    columns = [np.ones_like(x), x, y]
    if degree == 2:
        columns += [x * y, x**2, y**2]
    return np.column_stack(columns)


class ScreenCalibration:
    """Polynomial mapping from uncalibrated gaze to screen fractions.

    Attributes:
        degree: 1 or 2, or None before ``fit``.
        mouth: The person's resting mouth. If given, ``transform`` computes the gaze again from the face
            with the mouth held still (``GazeModel.FIXED_MOUTH``).
        seen_at: For each point of the calibration, where the mapping puts the gaze that was measured
            there. This is not exactly the point, because no simple mapping fits all of them.
    """

    def __init__(self) -> None:
        self.degree: int | None = None
        self.mouth: RestingMouth | None = None
        self.seen_at: dict[tuple[float, float], tuple[float, float]] = {}
        self._center = np.zeros(2)
        self._scale = np.ones(2)
        self._coefficients = np.zeros((0, 2))

    def fit(self, camera_xy: FloatArray, screen_xy: FloatArray) -> None:
        """Learn from matching points, both of shape (n, 2).

        An affine and a quadratic mapping are compared by leaving out one point at a time, and the
        better one is fitted to all points.
        """
        if camera_xy.shape != screen_xy.shape or camera_xy.ndim != 2 or camera_xy.shape[1] != 2:
            raise ValueError(f"Expected two (n, 2) arrays, got {camera_xy.shape}, {screen_xy.shape}")
        if len(camera_xy) < 5:
            raise CalibrationError(f"{len(camera_xy)} points are too few for a calibration")
        self._center = camera_xy.mean(axis=0)
        self._scale = camera_xy.std(axis=0)
        if np.any(self._scale < 1e-6):
            raise CalibrationError("The gaze did not move while the points were shown")
        scaled = (camera_xy - self._center) / self._scale
        candidates = [d for d in DEGREES if len(camera_xy) >= _terms(scaled[:1], d).shape[1] + 2]
        self.degree = min(candidates, key=lambda d: self._left_out_error(scaled, screen_xy, d))
        self._coefficients = np.linalg.lstsq(_terms(scaled, self.degree), screen_xy, rcond=None)[0]

    @staticmethod
    def _left_out_error(scaled: FloatArray, screen_xy: FloatArray, degree: int) -> float:
        terms = _terms(scaled, degree)
        errors = []
        for left_out in range(len(terms)):
            kept = np.arange(len(terms)) != left_out
            coefficients = np.linalg.lstsq(terms[kept], screen_xy[kept], rcond=None)[0]
            errors.append(np.linalg.norm(terms[left_out] @ coefficients - screen_xy[left_out]))
        return float(np.mean(errors))

    def to_screen(self, camera_xy: FloatArray) -> FloatArray:
        """Convert points of shape (n, 2). Results outside [0, 1] lie outside the screen."""
        if self.degree is None:
            raise RuntimeError("Calibrate before converting gaze")
        scaled = (np.atleast_2d(camera_xy) - self._center) / self._scale
        return _terms(scaled, self.degree) @ self._coefficients

    def moved(self, shift_xy: FloatArray) -> ScreenCalibration:
        """Return the same mapping with all its results moved by ``shift_xy``, in screen fractions."""
        moved = ScreenCalibration.from_dict(self.to_dict())
        moved._coefficients[0] += shift_xy  # the constant term
        return moved

    def transform(self, sample: GazeSample, face: FaceMeasurement | None = None) -> GazeSample:
        """Convert an uncalibrated sample to screen fractions. Lost samples stay lost.

        ``face`` is the face behind the sample. It is only needed with a ``mouth``.
        """
        if sample.space not in UNCALIBRATED_SPACES:
            raise ValueError(f"Expected uncalibrated gaze, got {sample.space.value}")
        if not sample.valid:
            return replace(sample, space=CoordinateSpace.NORMALIZED)
        camera_xy = (sample.x, sample.y) if self.mouth is None else self.mouth.gaze(face)
        x, y = self.to_screen(np.array([camera_xy]))[0]
        return replace(sample, x=float(x), y=float(y), space=CoordinateSpace.NORMALIZED)

    def to_dict(self) -> dict[str, object]:
        """Return the parameters for saving."""
        return {
            "degree": self.degree,
            "center": self._center.tolist(),
            "scale": self._scale.tolist(),
            "coefficients": self._coefficients.tolist(),
            "mouth": None if self.mouth is None else self.mouth.to_dict(),
            "seen_at": [[*point, *seen] for point, seen in self.seen_at.items()],
        }

    @classmethod
    def from_dict(cls, values: dict) -> ScreenCalibration:
        """Restore saved parameters."""
        calibration = cls()
        calibration.degree = int(values["degree"])
        calibration._center = np.array(values["center"])
        calibration._scale = np.array(values["scale"])
        calibration._coefficients = np.array(values["coefficients"])
        if values.get("mouth"):
            calibration.mouth = RestingMouth(**values["mouth"])
        calibration.seen_at = {(x, y): (u, v) for x, y, u, v in values.get("seen_at", [])}
        return calibration


def fit_calibration(points: Sequence[CalibrationPoint], min_samples: int) -> ScreenCalibration:
    """Fit a calibration to the median gaze at each point, ignoring points with too few samples."""
    usable = [point for point in points if len(point.camera_xy) >= min_samples]
    calibration = ScreenCalibration()
    calibration.fit(
        np.array([np.median(point.camera_xy, axis=0) for point in usable]).reshape(-1, 2),
        np.array([point.screen_xy for point in usable], dtype=np.float64).reshape(-1, 2),
    )
    for point in usable:
        calibration.seen_at[point.screen_xy] = tuple(_find_gaze(calibration, point).tolist())
    return calibration


def _find_gaze(calibration: ScreenCalibration, point: CalibrationPoint) -> FloatArray:
    """Return the median gaze at a point, in screen fractions."""
    return np.median(calibration.to_screen(point.camera_xy), axis=0)


def correct_shift(
    calibration: ScreenCalibration, point: CalibrationPoint, min_samples: int
) -> tuple[ScreenCalibration, FloatArray]:
    """Move a calibration so that the gaze at one point lies where it lay during the calibration.

    A small head movement shifts the gaze by a similar distance everywhere on the screen, and one point
    is enough to undo that. Nothing else changes: if the gaze follows only a part of a movement, or is
    noisy, it still does. If the head has not moved, the calibration stays as it is. This would not be so
    if the gaze were moved onto the point itself, see ``ScreenCalibration.seen_at``.

    If the point was not part of the calibration, the gaze is moved onto it.

    Returns:
        The moved calibration, and by how much it was moved, in screen fractions.
    """
    if len(point.camera_xy) < min_samples:
        raise CalibrationError("Your eyes were not seen long enough at the point in the middle")
    before = calibration.seen_at.get(point.screen_xy, point.screen_xy)
    shift = np.array(before) - _find_gaze(calibration, point)
    return calibration.moved(shift), shift


def measure_quality(
    calibration: ScreenCalibration,
    points: Sequence[CalibrationPoint],
    min_samples: int,
    screen_mm: tuple[float, float],
    viewing_distance_mm: float,
) -> CalibrationQuality:
    """Measure errors on points that were not used for the fit."""
    usable = [point for point in points if len(point.camera_xy) >= min_samples]
    if not usable:
        raise CalibrationError("No validation point has enough valid gaze samples")
    # In units of the screen width on both axes, so that distances mean the same in all directions.
    aspect = np.array([1.0, screen_mm[1] / screen_mm[0]])
    distances, variances, step_variances = [], [], []
    for point in usable:
        gaze = calibration.to_screen(point.camera_xy) * aspect
        distances.append(np.linalg.norm(np.median(gaze, axis=0) - np.array(point.screen_xy) * aspect))
        variances.append(gaze.var(axis=0, ddof=1).mean())
        # The difference of two independent samples has twice the variance of one.
        step_variances.append(np.diff(gaze, axis=0).var(axis=0, ddof=1).mean() / 2)
    accuracy = float(np.mean(distances))
    accuracy_mm = accuracy * screen_mm[0]
    return CalibrationQuality(
        accuracy=accuracy,
        precision=float(np.sqrt(np.mean(variances))),
        sample_noise=float(np.sqrt(np.mean(step_variances))),
        accuracy_mm=accuracy_mm,
        accuracy_deg=float(np.degrees(np.arctan2(accuracy_mm, viewing_distance_mm))),
        n_points=len(usable),
    )


def find_calibration_objection(quality: CalibrationQuality, max_error_deg: float) -> str:
    """Return why a calibration is too poor for workload estimates, or an empty string.

    A large error means that the measured gaze depends on something else than the eyes, such as the head.
    The workload models would take those movements for unsteady pursuit.
    """
    if quality.accuracy_deg <= max_error_deg:
        return ""
    return (
        f"calibration error {quality.accuracy_deg:.1f} degrees, the limit is {max_error_deg:.1f}"
    )


def save_calibration(
    path: Path,
    calibration: ScreenCalibration,
    quality: CalibrationQuality,
    head: HeadPlace,
    context: dict[str, object],
) -> None:
    """Store a calibration.

    ``head`` is the head position it was made at, ``context`` the setup it belongs to (camera, screen,
    source).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    content = {
        "mapping": calibration.to_dict(),
        "quality": asdict(quality),
        "head": asdict(head),
        "context": context,
    }
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def load_calibration(
    path: Path, context: dict[str, object]
) -> tuple[ScreenCalibration, CalibrationQuality, HeadPlace]:
    """Read a stored calibration, and refuse one that belongs to another setup."""
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
        calibration = ScreenCalibration.from_dict(content["mapping"])
        quality = CalibrationQuality(**content["quality"])
        head = HeadPlace(**content["head"])
    except FileNotFoundError as error:
        raise CalibrationError(f"No saved calibration in {path}") from error
    except (KeyError, TypeError, ValueError) as error:
        raise CalibrationError(f"{path} is not a valid calibration file") from error
    if content.get("context") != context:
        raise CalibrationError("The saved calibration belongs to another camera, screen or source")
    return calibration, quality, head
