"""The common model interface and the decision steps the models share."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from typing import ClassVar

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import Config
from src.contracts import FloatArray, GazeSegment, Trial, WorkloadEstimate, WorkloadLevel
from src.data.preprocessing import minmax_normalize


class WorkloadEstimator(ABC):
    """A model that classifies gaze as low or high workload.

    Offline experiments and the webcam application call the same ``predict`` method, so both
    run identical research code.

    Work is split into feature extraction, which sees a single trial and learns nothing, and
    ``fit_features``, which learns and must only ever receive the training fold. Experiments can
    therefore extract features once without leaking information between folds.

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
    def extract_features(
        self, gaze: GazeSegment, target_xy: FloatArray | None = None
    ) -> FloatArray:
        """Compute the features of one stretch of gaze."""

    @abstractmethod
    def fit_features(
        self, features: Sequence[FloatArray], labels: Sequence[WorkloadLevel]
    ) -> None:
        """Train on the features of the training fold."""

    @abstractmethod
    def predict_features(self, features: FloatArray) -> WorkloadEstimate:
        """Classify one stretch of gaze from its features."""

    def fit(self, trials: Sequence[Trial]) -> None:
        """Train on labelled trials. Must only ever receive the training fold."""
        features = [self.extract_features(t.gaze, t.target_xy) for t in trials]
        self.fit_features(features, [t.workload for t in trials])

    def predict(self, gaze: GazeSegment, target_xy: FloatArray | None = None) -> WorkloadEstimate:
        """Classify one stretch of gaze.

        Args:
            gaze: Gaze after ``preprocess``, in screen coordinates.
            target_xy: Stimulus positions. Models without ``requires_target`` only use them to
                scale the coordinates, and only if so configured.
        """
        return self.predict_features(self.extract_features(gaze, target_xy))


class SvmEstimator(WorkloadEstimator):
    """Base of the two models that end in a support vector machine."""

    _svm: Pipeline | None = None

    @abstractmethod
    def _new_svm(self) -> Pipeline:
        """Create the untrained classifier from the configuration."""

    def fit_features(
        self, features: Sequence[FloatArray], labels: Sequence[WorkloadLevel]
    ) -> None:
        if len(set(labels)) < 2:
            raise ValueError("Training needs both low and high workload trials")
        self._svm = self._new_svm().fit(np.stack(features), np.asarray(labels, dtype=int))

    def predict_features(self, features: FloatArray) -> WorkloadEstimate:
        if self._svm is None:
            raise RuntimeError("Call fit before predict")
        score = float(self._svm.decision_function(features[np.newaxis])[0])
        return WorkloadEstimate(WorkloadLevel(int(score > 0)), score)


def normalize_gaze(
    gaze_xy: FloatArray, target_xy: FloatArray | None, method: str, screen_px: Sequence[int]
) -> FloatArray:
    """Bring gaze to a common scale.

    Args:
        gaze_xy: Gaze in screen pixels, shape (n, 2).
        target_xy: Stimulus positions, needed by ``minmax_from_target``.
        method: ``minmax_from_target`` scales with the range of the stimulus, as in section 2.1 of
            the paper. ``screen`` divides by the screen size and works without a stimulus.
        screen_px: Screen width and height.
    """
    if method == "minmax_from_target":
        if target_xy is None:
            raise ValueError("Normalization 'minmax_from_target' needs the target path")
        return minmax_normalize(gaze_xy, target_xy)
    if method == "screen":
        return gaze_xy / np.asarray(screen_px, dtype=np.float64)
    raise ValueError(f"Unknown normalization '{method}'")


def build_svm(
    kernel: str, c: float, standardize: bool, seed: int, smote_neighbors: int | None = None
) -> Pipeline:
    """Create the untrained SVM used by the Kosch and Kalman models.

    With ``smote_neighbors``, SMOTE becomes a pipeline step. It then runs only inside ``fit``, so
    neither the scaler nor SMOTE ever sees test data.
    """
    steps: list[tuple[str, object]] = []
    if standardize:
        steps.append(("scale", StandardScaler()))
    if smote_neighbors is not None:
        steps.append(("smote", SMOTE(k_neighbors=smote_neighbors, random_state=seed)))
    steps.append(("svm", SVC(kernel=kernel, C=c)))
    return Pipeline(steps)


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
