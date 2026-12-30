"""Gaze estimation from camera frames.

The paper uses the ``gazetimation`` library (version 0.2.3), which cannot run with current
packages: it calls ``mediapipe.solutions``, which MediaPipe has removed, and converts arrays in a
way NumPy 2.4 rejects. ``gazetimation_arrows`` is therefore a port of its calculation,
``Gazetimation.calculate_head_eye_poses``, Copyright (c) 2022 paul, MIT licence
(``licenses/gazetimation.txt``). With ``PoseFit.LIBRARY`` it returns the same numbers as the original.

Deviations from the library:

* MediaPipe's Face Landmarker finds the 478 landmarks instead of the removed Face Mesh.
* ``PoseFit.LEAST_SQUARES``: the library fits its face model with RANSAC and a tolerance of 3 mm. Faces
  that differ more from the model, or are turned, give no result at all. Least squares uses all six
  points and always gives one.

``GazeModel.GAZETIMATION`` is the library's gaze point in the camera image, which also moves with the
head. Three alternatives exist for comparison. They are additions of this project:

* ``GazeModel.FIXED_MOUTH``: the same point, computed with chin and mouth held still, see
  ``RestingMouth``.
* ``GazeModel.ARROW``: the same point relative to the pupil.
* ``GazeModel.HEAD_COMPENSATED``: a calculation of its own, see ``head_compensated_gaze``.

The result is an approximation from an RGB image and not equivalent to the 250 Hz infrared eye tracker
behind the dataset.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.contracts import CoordinateSpace, FaceMeasurement, FloatArray, GazeSample
from src.eye_tracking.webcam import Frame

# Landmarks used by gazetimation: nose tip, chin, outer eye corners, mouth corners.
FACE_LANDMARKS = (4, 152, 263, 33, 287, 57)
PUPIL_LANDMARKS = (468, 473)
INNER_LIPS = (13, 14)
# The library's 3D face model in millimetres, in the order of FACE_LANDMARKS.
FACE_MODEL = np.array(
    [
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ]
)
# Chin and mouth corners, the points that move when a person speaks: their places in FACE_LANDMARKS, and
# how far they lie in front of the outer eye corners in the library's face model.
MOUTH_POINTS = [1, 4, 5]
MOUTH_DEPTHS = FACE_MODEL[MOUTH_POINTS, 2] - FACE_MODEL[2:4, 2].mean()
EYE_BALL_CENTERS = (np.array([[29.05], [32.7], [-39.5]]), np.array([[-29.05], [32.7], [-39.5]]))
GAZE_DISTANCE = 10
HEAD_POSE_DEPTH = 40

# (upper lid, lower lid, outer corner, inner corner) of both eyes.
EYELIDS = ((159, 145, 33, 133), (386, 374, 263, 362))
# Lid distance divided by eye width of a normally open eye. ASSUMPTION, varies between people.
OPEN_EYE_RATIO = 0.25

# Corners of both eyes, in the order of PUPIL_LANDMARKS.
EYE_CORNERS = ((33, 133), (263, 362))
# ASSUMPTIONS about an average eye in millimetres. Calibration absorbs most of the difference to a real
# one as long as the head stays still.
EYE_RADIUS = 12.0  # center of the eyeball to the iris
CORNER_TO_CENTER = 6.5  # how far the center lies behind the eye corners
# MediaPipe computes the head pose for a camera with this vertical field of view.
MEDIAPIPE_FIELD_OF_VIEW = 63.0


class GazeModel(str, Enum):
    """How gaze is computed from the landmarks."""

    GAZETIMATION = "gazetimation"  # the library's gaze point, as the paper uses it
    FIXED_MOUTH = "gazetimation_fixed_mouth"  # the same with chin and mouth corners held still
    ARROW = "gazetimation_arrow"  # the same point relative to the pupil
    HEAD_COMPENSATED = "head_compensated"

    @property
    def space(self) -> CoordinateSpace:
        """Coordinate space of the result."""
        if self is not GazeModel.HEAD_COMPENSATED:
            return CoordinateSpace.CAMERA_PX
        return CoordinateSpace.CAMERA_MM


class PoseFit(str, Enum):
    """How the face model is fitted to the landmarks."""

    LIBRARY = "library"
    LEAST_SQUARES = "least_squares"


class GazeEstimator(Protocol):
    """Anything that turns a camera frame into a gaze sample."""

    def estimate(self, frame: Frame) -> GazeSample:
        """Return gaze in camera pixels. ``valid`` is False when no usable eyes are found."""
        ...


def gazetimation_arrows(
    landmarks_px: FloatArray, frame_width: int, frame_height: int, pose_fit: PoseFit
) -> tuple[FloatArray, FloatArray] | None:
    """Compute the pupils and gaze points of both eyes like gazetimation 0.2.3.

    Args:
        landmarks_px: Face landmarks in camera pixels, shape (478, 2).
        frame_width: Width of the camera image, also used as focal length, as in the library.
        frame_height: Height of the camera image.
        pose_fit: How image points are mapped to the 3D face model.

    Returns:
        Pupils and gaze points in camera pixels, each of shape (2, 2), or None if the pose cannot
        be computed. Integer rounding of the 3D points is part of the library and kept.
    """
    image_points = landmarks_px[list(FACE_LANDMARKS)].astype(np.float64)
    pupils = landmarks_px[list(PUPIL_LANDMARKS)].astype(np.float64)
    return _compute_arrows(image_points, pupils, frame_width, frame_height, pose_fit)


def _compute_arrows(
    image_points: FloatArray,
    pupils: FloatArray,
    frame_width: int,
    frame_height: int,
    pose_fit: PoseFit,
) -> tuple[FloatArray, FloatArray] | None:
    """Do the work of ``gazetimation_arrows`` for six points of the face and two pupils."""
    import cv2

    camera_matrix = np.array(
        [[frame_width, 0, frame_width / 2], [0, frame_width, frame_height / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    distortion = np.zeros((4, 1))
    solved, rotation, translation = cv2.solvePnP(
        FACE_MODEL, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if pose_fit is PoseFit.LIBRARY:
        flat_points = np.hstack([image_points, np.zeros((len(image_points), 1))])
        success, transformation, _ = cv2.estimateAffine3D(flat_points, FACE_MODEL)
        if not success:
            return None
    else:
        homogeneous = np.hstack([image_points, np.ones((len(image_points), 1))])
        columns = np.linalg.lstsq(homogeneous, FACE_MODEL, rcond=None)[0].T
        transformation = np.insert(columns, 2, 0.0, axis=1)
    if not solved:
        return None

    def project(point: tuple[int, int, int]) -> FloatArray:
        projected, _ = cv2.projectPoints(
            np.array([point], dtype=np.float64), rotation, translation, camera_matrix, distortion
        )
        return projected.reshape(2)

    gaze_points = []
    for pupil, center in zip(pupils, EYE_BALL_CENTERS):
        pupil_world = transformation @ np.array([[pupil[0], pupil[1], 0, 1]]).T
        gaze_3d = center + (pupil_world - center) * GAZE_DISTANCE
        gaze_direction = project((int(gaze_3d[0, 0]), int(gaze_3d[1, 0]), int(gaze_3d[2, 0])))
        head_pose = project((int(pupil_world[0, 0]), int(pupil_world[1, 0]), HEAD_POSE_DEPTH))
        # Subtracting the head pose is the library's correction for head rotation.
        gaze_points.append(pupil + (gaze_direction - pupil) - (head_pose - pupil))
    return pupils, np.array(gaze_points)


def measure_face(
    landmarks_px: FloatArray,
    head_matrix: FloatArray,
    frame_width: int,
    frame_height: int,
    arrow: FloatArray,
) -> FaceMeasurement:
    """Read head pose, eye position and mouth from the landmarks.

    Args:
        landmarks_px: Face landmarks in camera pixels, shape (478, 2).
        head_matrix: MediaPipe's facial transformation matrix, shape (4, 4), in centimetres, with y up
            and z towards the viewer.
        frame_width: Width of the camera image, also used as focal length, as in gazetimation.
        frame_height: Height of the camera image.
        arrow: Gaze arrow of gazetimation, only passed on.
    """
    # From MediaPipe's axes to image axes: y down, z away from the camera.
    rotation = np.diag([1.0, -1.0, -1.0]) @ head_matrix[:3, :3]
    forward = rotation[:, 2]  # where the face points to
    yaw = np.degrees(np.arctan2(forward[0], -forward[2]))
    pitch = np.degrees(np.arcsin(np.clip(forward[1], -1, 1)))
    roll = np.degrees(np.arctan2(rotation[1, 0], rotation[0, 0]))

    # The same face size in the image means a longer distance for a longer focal length.
    mediapipe_focal = frame_height / 2 / np.tan(np.radians(MEDIAPIPE_FIELD_OF_VIEW / 2))
    depth = -head_matrix[2, 3] * 10 * frame_width / mediapipe_focal
    corners = landmarks_px[np.array(EYE_CORNERS)].mean(axis=1)
    irises = landmarks_px[list(PUPIL_LANDMARKS)]
    mm_per_px = depth / frame_width
    head_xy = (corners.mean(axis=0) - (frame_width / 2, frame_height / 2)) * mm_per_px
    eye_xy = (irises - corners).mean(axis=0) * mm_per_px
    upper_lip, lower_lip = landmarks_px[list(INNER_LIPS)]
    mouth_open = np.linalg.norm(upper_lip - lower_lip) * mm_per_px
    values = (yaw, pitch, roll, *head_xy, depth, *eye_xy, *arrow, mouth_open)
    points = landmarks_px[list(FACE_LANDMARKS + PUPIL_LANDMARKS)].ravel()
    return FaceMeasurement(*(float(value) for value in values), tuple(points.tolist()))


def _forward(face: FaceMeasurement) -> FloatArray:
    """Return the direction the face points to, in image axes."""
    yaw, pitch = np.radians([face.head_yaw, face.head_pitch])
    return np.array([np.sin(yaw) * np.cos(pitch), np.sin(pitch), -np.cos(yaw) * np.cos(pitch)])


def _head_axes(face: FaceMeasurement) -> FloatArray:
    """Return the axes of the head as columns, in image axes: to the person's left, up, forward."""
    forward, roll = _forward(face), np.radians(face.head_roll)
    side = np.array([np.cos(roll), np.sin(roll), 0.0])
    side[2] = -(side @ forward) / forward[2]  # makes it perpendicular to forward
    side /= np.linalg.norm(side)
    return np.column_stack([side, np.cross(forward, side), forward])


class RestingMouth:
    """Where the chin and the corners of one person's mouth lie on the face while the mouth is closed.

    gazetimation finds the head from six points of the face. Three of them move when a person speaks, and
    the library takes this for a movement of the head. ``gaze`` repeats its calculation with these three
    points held still on the face. They then only move with MediaPipe's head pose, which rests on points
    of the eyes, the nose and the cheeks, and on none of the lips or the chin.

    Attributes:
        places_mm: Chin, left and right corner of the mouth, seen from the middle between the eyes: to the
            person's left, up and forward, shape (3, 3).
        image_size_px: Width and height of the camera image.
    """

    def __init__(self, places_mm: FloatArray, image_size_px: tuple[int, int]) -> None:
        self.places_mm = np.asarray(places_mm, dtype=np.float64)
        self.image_size_px = tuple(image_size_px)

    @classmethod
    def learn(
        cls, faces: Sequence[FaceMeasurement], image_size_px: tuple[int, int]
    ) -> RestingMouth | None:
        """Take the median place over many frames, so that the mouth may be open in a few of them.

        Returns None if no face has its points, as in older recordings and with simulated gaze.
        """
        width, height = image_size_px
        places = []
        for face in faces:
            seen = np.reshape(face.points_px, (-1, 2))[MOUTH_POINTS]
            if not np.isfinite(seen).all():
                continue
            # One image shows the direction of a point, but not its distance. The point lies where the
            # line of sight reaches the depth that it has in the library's face model.
            axes = _head_axes(face)
            camera = -np.array([face.head_x, face.head_y, face.head_z]) @ axes
            sight = np.column_stack([(seen - (width / 2, height / 2)) / width, np.ones(3)]) @ axes
            steps = (MOUTH_DEPTHS - camera[2]) / sight[:, 2]
            places.append(camera + steps[:, None] * sight)
        return cls(np.median(places, axis=0), image_size_px) if places else None

    def gaze(self, face: FaceMeasurement) -> tuple[float, float]:
        """Return gazetimation's gaze point for this face with the mouth at rest, in camera pixels."""
        width, height = self.image_size_px
        points = np.reshape(face.points_px, (-1, 2))
        placed = self.places_mm @ _head_axes(face).T + (face.head_x, face.head_y, face.head_z)
        points[MOUTH_POINTS] = placed[:, :2] / placed[:, 2:] * width + (width / 2, height / 2)
        n_face = len(FACE_LANDMARKS)
        # Least squares always gives a result, see PoseFit.
        _, gaze = _compute_arrows(
            points[:n_face], points[n_face:], width, height, PoseFit.LEAST_SQUARES
        )
        x, y = gaze.mean(axis=0)
        return float(x), float(y)

    def to_dict(self) -> dict[str, object]:
        """Return the values for saving."""
        return {"places_mm": self.places_mm.tolist(), "image_size_px": list(self.image_size_px)}


def head_compensated_gaze(face: FaceMeasurement) -> tuple[float, float]:
    """Compute where the line of sight meets the plane through the camera, in millimetres.

    The eye is a ball whose center lies behind the eye corners. When the head turns, the corners move
    relative to that center, which looks like an eye movement. Here the center is computed from the head
    pose, and the line from it through the iris is followed to the plane of the screen. The result is
    therefore the same whether a person looks at a point with the eyes or by turning the head.
    """
    center = np.array([face.head_x, face.head_y, face.head_z]) - CORNER_TO_CENTER * _forward(face)
    # The iris is where the ray from the camera through its pixel first meets the ball.
    ray = np.array([face.head_x + face.eye_x, face.head_y + face.eye_y, face.head_z])
    ray = ray / np.linalg.norm(ray)
    middle = ray @ center
    depth = np.sqrt(max(middle**2 - center @ center + EYE_RADIUS**2, 0.0))
    sight = (middle - depth) * ray - center
    # A line of sight parallel to the screen would meet it nowhere. Limited to about 73 degrees.
    steps = center[2] / max(-sight[2], 0.3 * EYE_RADIUS)
    x, y = center[:2] + steps * sight[:2]
    return float(x), float(y)


def repeat_gaze(
    face: FaceMeasurement, model: GazeModel, mouth: RestingMouth | None = None
) -> tuple[float, float]:
    """Compute the gaze of any calculation from a measured face, without its image.

    Args:
        face: The recorded face.
        model: Which calculation to repeat.
        mouth: Needed for ``GazeModel.FIXED_MOUTH`` only.

    Returns:
        x and y in ``model.space``. NaN if the face lacks the values, as in older recordings.
    """
    if model is GazeModel.HEAD_COMPENSATED:
        return head_compensated_gaze(face)
    if model is GazeModel.FIXED_MOUTH:
        return (float("nan"),) * 2 if mouth is None else mouth.gaze(face)
    x, y = face.arrow_x, face.arrow_y
    if model is GazeModel.GAZETIMATION:
        pupils = np.reshape(face.points_px, (-1, 2))[len(FACE_LANDMARKS) :]
        x, y = np.array([x, y]) + pupils.mean(axis=0)
    return float(x), float(y)


def eye_openness(landmarks_px: FloatArray) -> float:
    """Return how far the eyes are open, from 0 (closed) to 1 (normally open or wider).

    MediaPipe returns no confidence for a face, and its landmarks keep moving during a blink. Lid
    distance is the quality indicator that can be measured instead.
    """
    ratios = []
    for upper, lower, outer, inner in EYELIDS:
        height = np.linalg.norm(landmarks_px[upper] - landmarks_px[lower])
        width = np.linalg.norm(landmarks_px[outer] - landmarks_px[inner])
        ratios.append(height / max(width, 1e-6))
    return float(np.clip(np.mean(ratios) / OPEN_EYE_RATIO, 0.0, 1.0))


class FaceLandmarkGazeEstimator:
    """MediaPipe face landmarks followed by one of the gaze calculations.

    ``GAZETIMATION`` gives the mean gaze point of both eyes in camera pixels, ``HEAD_COMPENSATED`` a point
    in millimetres. ``FIXED_MOUTH`` gives the same as ``GAZETIMATION`` here, because the resting mouth is
    only known after the calibration. ``ScreenCalibration`` then holds it still. ``confidence`` is
    ``eye_openness``.

    Args:
        model_path: MediaPipe's ``face_landmarker.task``.
        min_openness: Below this openness the eyes count as closed and the sample as lost.
        pose_fit: How gazetimation's face model is fitted to the landmarks.
        gaze_model: Which calculation gives the gaze.

    Attributes:
        landmarks_px: Landmarks of the latest frame, or None without a face.
        face: Head pose and eye position of the latest frame, or None without usable eyes.
    """

    def __init__(
        self,
        model_path: Path,
        min_openness: float,
        pose_fit: PoseFit = PoseFit.LEAST_SQUARES,
        gaze_model: GazeModel = GazeModel.GAZETIMATION,
    ) -> None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"{model_path} is missing. Run: python3.13 -m src.main download-face-model"
            )
        import mediapipe

        vision = mediapipe.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mediapipe.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1,
            output_facial_transformation_matrixes=True,
        )
        self.min_openness = min_openness
        self.pose_fit = pose_fit
        self.gaze_model = gaze_model
        self.landmarks_px: FloatArray | None = None
        self.face: FaceMeasurement | None = None
        self._mediapipe = mediapipe
        self._landmarker: Any = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def close(self) -> None:
        """Free the face model."""
        self._landmarker.close()

    def estimate(self, frame: Frame) -> GazeSample:
        self.landmarks_px, head_matrix = self._find_face(frame)
        self.face = None
        space = self.gaze_model.space
        if self.landmarks_px is None or head_matrix is None:
            return GazeSample.lost(frame.frame_id, frame.timestamp_s, space)
        openness = eye_openness(self.landmarks_px)
        lost = GazeSample.lost(frame.frame_id, frame.timestamp_s, space, openness)
        height, width = frame.image.shape[:2]
        arrows = gazetimation_arrows(self.landmarks_px, width, height, self.pose_fit)
        if arrows is None:
            # Only possible with PoseFit.LIBRARY. The other calculation does not need the arrow.
            arrow = point = np.full(2, np.nan)
        else:
            arrow = (arrows[1] - arrows[0]).mean(axis=0)
            point = arrows[1].mean(axis=0)
        self.face = measure_face(self.landmarks_px, head_matrix, width, height, arrow)
        if self.gaze_model in (GazeModel.GAZETIMATION, GazeModel.FIXED_MOUTH):
            x, y = point
        elif self.gaze_model is GazeModel.ARROW:
            x, y = arrow
        else:
            x, y = head_compensated_gaze(self.face)
        if openness < self.min_openness or not np.isfinite([x, y]).all():
            return lost
        return GazeSample(
            frame.frame_id, frame.timestamp_s, float(x), float(y), space, openness, True
        )

    def _find_face(self, frame: Frame) -> tuple[FloatArray | None, FloatArray | None]:
        """Return the landmarks in camera pixels and the head matrix."""
        import cv2

        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        image = self._mediapipe.Image(image_format=self._mediapipe.ImageFormat.SRGB, data=rgb)
        # MediaPipe requires strictly increasing milliseconds.
        self._last_ms = max(self._last_ms + 1, round(frame.timestamp_s * 1000))
        result = self._landmarker.detect_for_video(image, self._last_ms)
        if not result.face_landmarks or not result.facial_transformation_matrixes:
            return None, None
        height, width = frame.image.shape[:2]
        points = [(point.x * width, point.y * height) for point in result.face_landmarks[0]]
        return np.array(points), np.asarray(result.facial_transformation_matrixes[0], np.float64)
