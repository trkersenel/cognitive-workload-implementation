"""The common model interface and the decision steps the models share."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import ClassVar

from sklearn.pipeline import Pipeline

from src.config import Config
from src.contracts import FloatArray, GazeSegment, Trial, WorkloadEstimate, WorkloadLevel


class WorkloadEstimator(ABC):
    """A model that classifies gaze as low or high workload.

    Offline experiments and the webcam application call the same ``predict`` method, so both
    run identical research code.

    Attributes:
        name: Identifier used in the configuration and on the command line.
        requires_target: True if the model needs the stimulus position. Such a model cannot
            run in the webcam application, where the target is unknown.
    """

    name: ClassVar[str]
    requires_target: ClassVar[bool]

    def __init__(self, config: Config) -> None:
        self.config = config

    @abstractmethod
    def fit(self, trials: Sequence[Trial]) -> None:
        """Train on labelled trials. Must only ever receive the training fold."""

    @abstractmethod
    def predict(self, gaze: GazeSegment, target_xy: FloatArray | None = None) -> WorkloadEstimate:
        """Classify one stretch of gaze.

        Args:
            gaze: Gaze after ``preprocess``, in screen coordinates.
            target_xy: Stimulus positions, only for models with ``requires_target``.
        """


def build_svm(
    kernel: str, c: float, standardize: bool, seed: int, smote_neighbors: int | None = None
) -> Pipeline:
    """Create the untrained SVM used by the Kosch and Kalman models.

    With ``smote_neighbors``, SMOTE becomes a pipeline step, so it only ever sees training data.
    """
    raise NotImplementedError("Phase 2, M2")


def classify_by_threshold(deviation: float, threshold: float) -> WorkloadLevel:
    """Return HIGH when the spline deviation exceeds the threshold."""
    raise NotImplementedError("Phase 2, M4")


def select_adaptive_threshold(
    correlation: float,
    thresholds: Mapping[str, float],
    correlation_ranges: Mapping[str, Sequence[float]],
) -> float:
    """Choose a threshold from the correlation between the spline axes."""
    raise NotImplementedError("Phase 2, M4")
