"""Real-time logic: smoothing, sliding window, classification, majority vote.

It consumes gaze samples from any source, so it can be tested with recorded data and has no
dependency on a camera or a display.
"""

from __future__ import annotations

from collections.abc import Sequence
from enum import Enum

from src.config import Config
from src.contracts import GazeSample, WorkloadLevel
from src.models.classifier import WorkloadEstimator


class Indicator(str, Enum):
    """State shown to the user, with the paper's colors."""

    LOW = "green"
    HIGH = "red"
    UNCERTAIN = "gray"


def majority_vote(levels: Sequence[WorkloadLevel]) -> WorkloadLevel:
    """Return the most frequent of the recent decisions."""
    raise NotImplementedError("Phase 2, M6: vote length and tie rule are not known yet")


class WorkloadMonitor:
    """Turns a stream of gaze samples into a stable workload estimate."""

    def __init__(self, estimator: WorkloadEstimator, config: Config) -> None:
        if estimator.requires_target:
            raise ValueError(
                f"'{estimator.name}' needs the target position, which is unknown in real time"
            )
        self.estimator = estimator
        self.config = config

    def update(self, sample: GazeSample | None) -> Indicator:
        """Add a calibrated sample, or None if no face was found, and return the current state."""
        raise NotImplementedError("Phase 2, M6")
