"""The moving target of the smooth pursuit task.

Shapes, sizes and speeds copy the stimulus of Kosch et al. (2018), measured in the target files of the
dataset. Positions are computed on the dataset's screen (1680 x 1050 pixels) and returned as fractions
of the screen, so the task looks the same on every screen with a similar shape.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import Config
from src.contracts import FloatArray, TargetSpeed, TrajectoryType


@dataclass(frozen=True)
class Stimulus:
    """A target that moves along a fixed path.

    Attributes:
        trajectory: Shape of the path.
        speed_px_s: Speed on the dataset's screen in pixels per second. For the circle it is the speed
            along the path, for the other shapes the horizontal speed, as in the dataset.
        speed_name: ``slow`` or ``fast`` for the dataset's speeds, ``custom`` for any other.
        geometry: Size of the path in pixels, from ``stimulus.geometry`` in the configuration.
        screen_px: Width and height of the dataset's screen.
    """

    trajectory: TrajectoryType
    speed_px_s: float
    speed_name: str
    geometry: dict[str, float]
    screen_px: tuple[int, int]

    def __post_init__(self) -> None:
        if not self.speed_px_s > 0:
            raise ValueError(f"The target speed must be positive, got {self.speed_px_s}")

    def position(self, elapsed_s: FloatArray | float) -> FloatArray:
        """Return the target position as screen fractions, shape (n, 2) or (2,) for one time."""
        travelled = np.asarray(elapsed_s, dtype=np.float64) * self.speed_px_s
        if self.trajectory is TrajectoryType.CIRCULAR:
            xy = self._circle(travelled)
        elif self.trajectory is TrajectoryType.RECTANGULAR:
            xy = self._rectangle(travelled)
        else:
            xy = self._sine(travelled)
        return xy / np.asarray(self.screen_px, dtype=np.float64)

    def extent(self, duration_s: float) -> FloatArray:
        """Return the top left and bottom right corner of the path as screen fractions.

        Only the part covered within ``duration_s`` counts, as in the dataset, where the target's
        range within a trial scales the coordinates.
        """
        path = self.position(np.arange(0, duration_s, 0.01))
        return np.array([path.min(axis=0), path.max(axis=0)])

    def _circle(self, travelled: FloatArray) -> FloatArray:
        g = self.geometry
        angle = travelled / g["radius"]  # starts at the right and moves down, as in the dataset
        return np.stack(
            [
                g["center_x"] + g["radius"] * np.cos(angle),
                g["center_y"] + g["radius"] * np.sin(angle),
            ],
            axis=-1,
        )

    def _rectangle(self, travelled: FloatArray) -> FloatArray:
        g = self.geometry
        width = g["right"] - g["left"]
        # The target needs longer for the vertical sides, so they count as longer.
        height = (g["bottom"] - g["top"]) / g["vertical_speed"]
        # Clockwise from the top left corner.
        corners_at = np.array([0, width, width + height, 2 * width + height, 2 * (width + height)])
        along = np.mod(travelled, corners_at[-1])
        x = np.interp(along, corners_at, [g["left"], g["right"], g["right"], g["left"], g["left"]])
        y = np.interp(along, corners_at, [g["top"], g["top"], g["bottom"], g["bottom"], g["top"]])
        return np.stack([x, y], axis=-1)

    def _sine(self, travelled: FloatArray) -> FloatArray:
        g = self.geometry
        width = g["right"] - g["left"]
        # The target turns around at both edges. It starts at the lowest point of a wave.
        offset = g["start"] - g["left"]
        x = g["left"] + width - np.abs(np.mod(offset + travelled, 2 * width) - width)
        middle, amplitude = (g["top"] + g["bottom"]) / 2, (g["bottom"] - g["top"]) / 2
        y = middle + amplitude * np.cos(2 * np.pi * (x - g["start"]) / g["wavelength"])
        return np.stack([x, y], axis=-1)


def create_stimulus(config: Config, trajectory: str, speed: str | float) -> Stimulus:
    """Create a target from the configuration.

    Args:
        config: Project configuration.
        trajectory: ``circular``, ``rectangular`` or ``sinusoidal``.
        speed: ``slow`` or ``fast`` for the speeds of the dataset, or a number of pixels per second
            on the dataset's screen.
    """
    shape = TrajectoryType(trajectory)
    if speed in [s.value for s in TargetSpeed]:
        name, value = str(speed), config.get(f"stimulus.speeds_px_s.{speed}.{shape.value}")
    else:
        name, value = "custom", float(speed)
    width, height = config.get("dataset.screen_size_px")
    return Stimulus(
        shape, float(value), name, config.get(f"stimulus.geometry.{shape.value}"), (width, height)
    )
