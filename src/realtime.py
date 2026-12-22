"""Real-time logic: sliding window, classification, majority vote.

It consumes gaze samples from any source, so it can be tested with recorded data and has no
dependency on a camera or a display.
"""

from __future__ import annotations

from collections.abc import Sequence

from src.config import Config
from src.contracts import GazeSample, WorkloadEstimate, WorkloadLevel
from src.models.classifier import WorkloadEstimator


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

    def update(self, sample: GazeSample) -> WorkloadEstimate | None:
        """Add a normalized sample. Return an estimate once a new window is complete."""
        raise NotImplementedError("Phase 2, M6")
