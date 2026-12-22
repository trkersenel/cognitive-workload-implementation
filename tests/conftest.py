"""Shared fixtures. All gaze data here is synthetic and only checks interfaces."""

import numpy as np
import pytest

from src.config import Config, load_config
from src.contracts import CoordinateSpace, GazeSegment


@pytest.fixture
def config() -> Config:
    return load_config()


@pytest.fixture
def circle_gaze() -> GazeSegment:
    """One second of a perfect circle at 250 Hz."""
    t = np.arange(250) / 250
    xy = 0.5 + 0.2 * np.column_stack([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)])
    return GazeSegment(t, xy, CoordinateSpace.NORMALIZED)
