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
* The library returns a gaze point in the camera image, which moves with the head. This module uses the
  arrow from the pupil to that point, which the library also provides.

The result is an approximation from an RGB image and not equivalent to the 250 Hz infrared eye tracker
behind the dataset.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from src.contracts import CoordinateSpace, FloatArray, GazeSample
from src.eye_tracking.webcam import Frame

# Landmarks used by gazetimation: nose tip, chin, outer eye corners, mouth corners.
FACE_LANDMARKS = (4, 152, 263, 33, 287, 57)
PUPIL_LANDMARKS = (468, 473)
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
EYE_BALL_CENTERS = (np.array([[29.05], [32.7], [-39.5]]), np.array([[-29.05], [32.7], [-39.5]]))
GAZE_DISTANCE = 10
HEAD_POSE_DEPTH = 40

# (upper lid, lower lid, outer corner, inner corner) of both eyes.
EYELIDS = ((159, 145, 33, 133), (386, 374, 263, 362))
# Lid distance divided by eye width of a normally open eye. ASSUMPTION, varies between people.
OPEN_EYE_RATIO = 0.25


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
    import cv2

    image_points = landmarks_px[list(FACE_LANDMARKS)].astype(np.float64)
    pupils = landmarks_px[list(PUPIL_LANDMARKS)].astype(np.float64)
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
    """MediaPipe face landmarks followed by gazetimation's gaze calculation.

    The gaze is the mean over both eyes of the arrow from pupil to gaze point, in camera pixels.
    ``confidence`` is ``eye_openness``.

    Args:
        model_path: MediaPipe's ``face_landmarker.task``.
        min_openness: Below this openness the eyes count as closed and the sample as lost.
        pose_fit: How the face model is fitted to the landmarks.
    """

    def __init__(
        self, model_path: Path, min_openness: float, pose_fit: PoseFit = PoseFit.LEAST_SQUARES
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
        )
        self.min_openness = min_openness
        self.pose_fit = pose_fit
        self.landmarks_px: FloatArray | None = None
        self._mediapipe = mediapipe
        self._landmarker: Any = vision.FaceLandmarker.create_from_options(options)
        self._last_ms = -1

    def close(self) -> None:
        """Free the face model."""
        self._landmarker.close()

    def estimate(self, frame: Frame) -> GazeSample:
        landmarks = self._find_landmarks(frame)
        self.landmarks_px = landmarks
        lost = GazeSample.lost(frame.frame_id, frame.timestamp_s, CoordinateSpace.CAMERA_PX)
        if landmarks is None:
            return lost
        openness = eye_openness(landmarks)
        height, width = frame.image.shape[:2]
        result = gazetimation_arrows(landmarks, width, height, self.pose_fit)
        if openness < self.min_openness or result is None:
            return GazeSample.lost(lost.frame_id, lost.timestamp_s, lost.space, openness)
        pupils, gaze_points = result
        x, y = (gaze_points - pupils).mean(axis=0)
        if not np.isfinite([x, y]).all():
            return lost
        return GazeSample(
            frame.frame_id, frame.timestamp_s, float(x), float(y), lost.space, openness, True
        )

    def _find_landmarks(self, frame: Frame) -> FloatArray | None:
        import cv2

        rgb = cv2.cvtColor(frame.image, cv2.COLOR_BGR2RGB)
        image = self._mediapipe.Image(image_format=self._mediapipe.ImageFormat.SRGB, data=rgb)
        # MediaPipe requires strictly increasing milliseconds.
        self._last_ms = max(self._last_ms + 1, round(frame.timestamp_s * 1000))
        faces = self._landmarker.detect_for_video(image, self._last_ms).face_landmarks
        if not faces:
            return None
        height, width = frame.image.shape[:2]
        return np.array([(point.x * width, point.y * height) for point in faces[0]])
