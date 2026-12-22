import numpy as np
import pytest

from src.contracts import CoordinateSpace, GazeSegment, TargetSpeed, TrajectoryType, Trial
from src.contracts import WorkloadLevel


def make_trial(gaze: GazeSegment, n_back: int = 0, target_xy: np.ndarray | None = None) -> Trial:
    target = gaze.xy if target_xy is None else target_xy
    return Trial(1, TrajectoryType.CIRCULAR, TargetSpeed.SLOW, n_back, gaze, target)


@pytest.mark.parametrize(
    "timestamps, xy",
    [
        (np.zeros((2, 1)), np.zeros((2, 2))),
        (np.array([0.0, 1.0]), np.zeros((3, 2))),
        (np.array([0.0, 1.0]), np.zeros((2, 3))),
        (np.array([0.0, 0.0]), np.zeros((2, 2))),
        (np.array([1.0, 0.0]), np.zeros((2, 2))),
        (np.array([0.0, np.nan]), np.zeros((2, 2))),
    ],
)
def test_gaze_segment_rejects_invalid_signals(timestamps, xy):
    with pytest.raises(ValueError):
        GazeSegment(timestamps, xy, CoordinateSpace.NORMALIZED)


def test_gaze_segment_accepts_lost_samples():
    segment = GazeSegment(np.array([0.0, 1.0]), np.full((2, 2), np.nan), CoordinateSpace.SCREEN_PX)
    assert len(segment) == 2


@pytest.mark.parametrize(
    "n_back, expected",
    [
        (0, WorkloadLevel.LOW),
        (1, WorkloadLevel.HIGH),
        (2, WorkloadLevel.HIGH),
        (3, WorkloadLevel.HIGH),
    ],
)
def test_binary_label_follows_the_paper(circle_gaze, n_back, expected):
    assert make_trial(circle_gaze, n_back).workload is expected


def test_trial_rejects_unknown_task_level(circle_gaze):
    with pytest.raises(ValueError, match="n_back"):
        make_trial(circle_gaze, n_back=4)


def test_trial_rejects_target_of_other_length(circle_gaze):
    with pytest.raises(ValueError, match="target_xy"):
        make_trial(circle_gaze, target_xy=circle_gaze.xy[:-1])
