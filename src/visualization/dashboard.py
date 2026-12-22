"""A minimal live overlay for the webcam application."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from src.realtime import Indicator


def draw_overlay(image: NDArray[np.uint8], indicator: Indicator) -> NDArray[np.uint8]:
    """Return a copy of a camera image with the green, red or gray indicator on it."""
    raise NotImplementedError("Phase 2, M6")
