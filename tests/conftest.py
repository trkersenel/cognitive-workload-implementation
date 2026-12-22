"""Shared fixtures. All gaze data here is synthetic and only checks interfaces."""

import numpy as np
import pytest

from src.config import Config, load_config
from src.contracts import (
    CoordinateSpace,
    GazeSegment,
    TargetSpeed,
    TrajectoryType,
    Trial,
)


@pytest.fixture(autouse=True)
def no_real_camera(monkeypatch):
    """No test may ever switch on the camera of the computer it runs on."""

    def refuse(*args, **kwargs):
        raise AssertionError("A test tried to open a real camera")

    monkeypatch.setattr("cv2.VideoCapture", refuse)


@pytest.fixture
def config() -> Config:
    return load_config()


@pytest.fixture
def circle_gaze() -> GazeSegment:
    """One second of a perfect circle at 250 Hz."""
    t = np.arange(250) / 250
    xy = 0.5 + 0.2 * np.column_stack([np.cos(2 * np.pi * t), np.sin(2 * np.pi * t)])
    return GazeSegment(t, xy, CoordinateSpace.NORMALIZED)


def pursuit_trial(
    participant: int,
    trajectory: TrajectoryType,
    speed: TargetSpeed,
    n_back: int,
    rng: np.random.Generator,
    n_samples: int = 1500,
) -> Trial:
    """A synthetic pursuit trial in pixels at 250 Hz. High workload adds slow drift and noise."""
    t = np.arange(n_samples) / 250
    turns = 0.25 if speed is TargetSpeed.SLOW else 0.4
    phase = 2 * np.pi * turns * t
    if trajectory is TrajectoryType.CIRCULAR:
        target = np.column_stack([815 + 500 * np.cos(phase), 500 + 500 * np.sin(phase)])
    elif trajectory is TrajectoryType.SINUSOIDAL:
        target = np.column_stack([840 + 800 * np.sin(phase / 4), 525 + 200 * np.sin(phase)])
    else:
        square = np.clip(1.6 * np.column_stack([np.cos(phase), np.sin(phase)]), -1, 1)
        target = np.array([840, 525]) + np.array([690, 425]) * square
    spread = 12.0 if n_back == 0 else 45.0
    drift = spread * np.sin(2 * np.pi * 0.7 * t[:, None] + rng.uniform(0, 6, 2))
    gaze = target + drift + rng.normal(0, spread / 4, (n_samples, 2))
    return Trial(
        participant,
        trajectory,
        speed,
        n_back,
        GazeSegment(t, gaze, CoordinateSpace.SCREEN_PX),
        target,
    )


def build_trials(participants: int = 3, seed: int = 0, n_samples: int = 1500) -> list[Trial]:
    """A small dataset with the design of the study: 21 trials per participant."""
    rng = np.random.default_rng(seed)
    return [
        pursuit_trial(participant, trajectory, speed, n_back, rng, n_samples)
        for participant in range(1, participants + 1)
        for trajectory in TrajectoryType
        for speed in TargetSpeed
        for n_back in range(4)
        if not (n_back == 0 and speed is TargetSpeed.FAST)
    ]


@pytest.fixture
def make_trials():
    """The function above as a fixture."""
    return build_trials
