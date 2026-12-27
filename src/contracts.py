"""Data contracts shared by the offline experiments and the webcam application."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, IntEnum

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


class TrajectoryType(str, Enum):
    """Stimulus shapes in the dataset."""

    RECTANGULAR = "rectangular"
    CIRCULAR = "circular"
    SINUSOIDAL = "sinusoidal"


class TargetSpeed(str, Enum):
    """Stimulus speeds in the dataset (450 and 650 px/s)."""

    SLOW = "slow"
    FAST = "fast"


class WorkloadLevel(IntEnum):
    """Binary class label. HIGH is the positive class."""

    LOW = 0
    HIGH = 1


class CoordinateSpace(str, Enum):
    """Where gaze coordinates live. Keeps camera pixels from being used as screen positions.

    * ``CAMERA_PX``: pixels of the camera image. gazetimation's gaze starts here, as the arrow from
      the pupil to the projected gaze point. It is a direction, not a position on the screen.
    * ``CAMERA_MM``: millimetres in the plane through the camera, which is roughly the plane of the
      screen. Head-compensated gaze starts here. Scale and offset are unknown before calibration.
    * ``NORMALIZED``: fractions of the screen. (0, 0) is the top left and (1, 1) the bottom right.
      Calibration converts live gaze to this space.
    * ``SCREEN_PX``: pixels of the dataset's screen (1680 x 1050), the space the models expect.
    """

    SCREEN_PX = "screen_px"
    NORMALIZED = "normalized"
    CAMERA_PX = "camera_px"
    CAMERA_MM = "camera_mm"


UNCALIBRATED_SPACES = (CoordinateSpace.CAMERA_PX, CoordinateSpace.CAMERA_MM)


@dataclass(frozen=True, eq=False)
class GazeSegment:
    """A continuous piece of gaze signal.

    Attributes:
        timestamps_s: Strictly increasing sample times in seconds, shape (n,).
        xy: Gaze positions, shape (n, 2). NaN marks a sample lost by the tracker.
        space: Coordinate space of ``xy``.
    """

    timestamps_s: FloatArray
    xy: FloatArray
    space: CoordinateSpace

    def __post_init__(self) -> None:
        if self.timestamps_s.ndim != 1:
            raise ValueError(f"timestamps_s must have shape (n,), got {self.timestamps_s.shape}")
        expected = (len(self.timestamps_s), 2)
        if self.xy.shape != expected:
            raise ValueError(f"xy must have shape {expected}, got {self.xy.shape}")
        if not np.all(np.isfinite(self.timestamps_s)):
            raise ValueError("timestamps_s must be finite")
        if np.any(np.diff(self.timestamps_s) <= 0):
            raise ValueError("timestamps_s must be strictly increasing")

    def __len__(self) -> int:
        return len(self.timestamps_s)


@dataclass(frozen=True, eq=False)
class Trial:
    """One recorded trial of the dataset.

    Attributes:
        participant_id: Participant identifier; the grouping key for cross-validation.
        trajectory: Stimulus shape.
        speed: Stimulus speed.
        n_back: Secondary task difficulty, 0 (no task) to 3.
        gaze: Recorded gaze.
        target_xy: Stimulus position at each gaze sample, in the same space as ``gaze``.
    """

    participant_id: int
    trajectory: TrajectoryType
    speed: TargetSpeed
    n_back: int
    gaze: GazeSegment
    target_xy: FloatArray

    def __post_init__(self) -> None:
        if self.n_back not in (0, 1, 2, 3):
            raise ValueError(f"n_back must be 0, 1, 2 or 3, got {self.n_back}")
        if self.target_xy.shape != self.gaze.xy.shape:
            raise ValueError(
                f"target_xy must have shape {self.gaze.xy.shape}, got {self.target_xy.shape}"
            )

    @property
    def workload(self) -> WorkloadLevel:
        """Label used by the paper: no secondary task is LOW, any n-back task is HIGH."""
        return WorkloadLevel.LOW if self.n_back == 0 else WorkloadLevel.HIGH


@dataclass(frozen=True)
class GazeSample:
    """One gaze estimate from a live source.

    Attributes:
        frame_id: Number of the camera frame, counted from 0.
        timestamp_s: When the frame reached the program, on a monotonic clock.
        x, y: Gaze position in ``space``. NaN when ``valid`` is False.
        space: Coordinate space of ``x`` and ``y``.
        confidence: Tracking quality from 0 to 1. See the gaze estimator for its meaning. It is
            not a probability.
        valid: False when no usable gaze was found, for example during a blink.
    """

    frame_id: int
    timestamp_s: float
    x: float
    y: float
    space: CoordinateSpace
    confidence: float
    valid: bool

    @classmethod
    def lost(
        cls, frame_id: int, timestamp_s: float, space: CoordinateSpace, confidence: float = 0.0
    ) -> GazeSample:
        """Create a sample for a frame without usable gaze."""
        return cls(frame_id, timestamp_s, math.nan, math.nan, space, confidence, False)

    def to_dict(self) -> dict[str, float | bool]:
        """Return the sample as a plain dictionary for other programs."""
        return {
            "timestamp": self.timestamp_s,
            "gaze_x": self.x,
            "gaze_y": self.y,
            "confidence": self.confidence,
            "tracking_valid": self.valid,
        }


# Left and right are the person's own.
FACE_POINTS = (
    "nose",
    "chin",
    "left_eye_corner",
    "right_eye_corner",
    "left_mouth_corner",
    "right_mouth_corner",
    "right_pupil",
    "left_pupil",
)


@dataclass(frozen=True)
class FaceMeasurement:
    """Head pose and eye position behind one gaze sample, before any calibration.

    It is recorded with every sample, so that errors can be traced to the head, the eyes or the mouth, and
    all gaze calculations can be repeated later without a new recording.

    Attributes:
        head_yaw, head_pitch, head_roll: Rotation of the head in degrees. Yaw grows when the face
            turns to the right of the image, pitch when it turns down.
        head_x, head_y, head_z: Point between the eyes in millimetres, seen from the camera: right and
            down in the image, and away from the camera. The scale is approximate.
        eye_x, eye_y: Iris relative to the middle of the eye corners, mean of both eyes, millimetres.
        arrow_x, arrow_y: Gaze arrow of gazetimation in camera pixels.
        mouth_open: Distance between the inner edges of the lips in millimetres.
        points_px: x and y of the eight points gazetimation works with, in camera pixels, in the order of
            ``FACE_POINTS``.
    """

    head_yaw: float
    head_pitch: float
    head_roll: float
    head_x: float
    head_y: float
    head_z: float
    eye_x: float
    eye_y: float
    arrow_x: float
    arrow_y: float
    mouth_open: float = float("nan")
    points_px: tuple[float, ...] = (float("nan"),) * (2 * len(FACE_POINTS))


@dataclass(frozen=True)
class WorkloadEstimate:
    """Output of a workload model.

    Attributes:
        level: Predicted class.
        score: The value the decision was based on (SVM margin or spline deviation).
            Scores of different models are not comparable.
    """

    level: WorkloadLevel
    score: float
