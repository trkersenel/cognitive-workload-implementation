"""Baseline of Kosch et al. (2018): distance to the known target and a linear SVM."""

from __future__ import annotations

from collections.abc import Sequence

from src.contracts import FloatArray, GazeSegment, Trial, WorkloadEstimate
from src.models.classifier import WorkloadEstimator


class KoschEstimator(WorkloadEstimator):
    """Gaze-to-target distance -> moving average -> linear SVM on the full signal."""

    name = "kosch"
    requires_target = True

    def fit(self, trials: Sequence[Trial]) -> None:
        raise NotImplementedError("Phase 2, M2")

    def predict(self, gaze: GazeSegment, target_xy: FloatArray | None = None) -> WorkloadEstimate:
        raise NotImplementedError("Phase 2, M2")
