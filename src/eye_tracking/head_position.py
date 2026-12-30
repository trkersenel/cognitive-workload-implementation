"""Where the head has to be, and whether it is there.

A calibration only holds for the head position it was made at. The paper does not describe any control
of the head. Here the person first moves into a rough outline. The place of the head during calibration is
the one to return to before each trial. The place at the point shown right before the trial is the
reference during it, and gaze recorded away from there is not used.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import astuple, dataclass

import numpy as np

from src.contracts import FaceMeasurement


@dataclass(frozen=True)
class HeadPlace:
    """A head position in the units of ``FaceMeasurement``: millimetres and degrees.

    ``yaw`` and ``pitch`` are None if any rotation is accepted.
    """

    x: float
    y: float
    z: float
    yaw: float | None = None
    pitch: float | None = None


@dataclass(frozen=True)
class HeadLimits:
    """Largest accepted distance from a ``HeadPlace``.

    Attributes:
        shift_mm: Sideways, and separately up and down.
        distance_mm: Towards the camera and away from it.
        turn_deg: Rotation to the side, and separately up and down.
    """

    shift_mm: float
    distance_mm: float
    turn_deg: float


def average_place(faces: Sequence[FaceMeasurement]) -> HeadPlace:
    """Return the median position and rotation."""
    rows = np.array([(f.head_x, f.head_y, f.head_z, f.head_yaw, f.head_pitch) for f in faces])
    return HeadPlace(*(float(value) for value in np.median(rows, axis=0)))


def find_head_correction(face: FaceMeasurement, place: HeadPlace, limits: HeadLimits) -> str:
    """Return what the person has to do to get back, or an empty string if the head is in place.

    Directions are the person's own. The image is not mirrored, so a person who moves to the right moves
    to the left of the image, towards smaller x.
    """
    x, y, z = face.head_x - place.x, face.head_y - place.y, face.head_z - place.z
    corrections = [
        (abs(z) / limits.distance_mm, "move closer" if z > 0 else "move back"),
        (abs(x) / limits.shift_mm, "move right" if x > 0 else "move left"),
        (abs(y) / limits.shift_mm, "move up" if y > 0 else "move down"),
    ]
    if place.yaw is not None and place.pitch is not None:
        turn = max(abs(face.head_yaw - place.yaw), abs(face.head_pitch - place.pitch))
        corrections.append((turn / limits.turn_deg, "turn your head back"))
    size, text = max(corrections)
    return text if size > 1 else ""


def share_in_place(
    faces: Sequence[FaceMeasurement], place: HeadPlace, limits: HeadLimits
) -> float:
    """Return the share of measurements with the head in place, or NaN without any."""
    if not faces:
        return float("nan")
    return sum(not find_head_correction(face, place, limits) for face in faces) / len(faces)


def is_measured(face: FaceMeasurement) -> bool:
    """Return True if the head pose is known. Recordings store a missing face as NaN."""
    return bool(np.isfinite(astuple(face)[:6]).all())
