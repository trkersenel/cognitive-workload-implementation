"""The four models compared in the paper, selectable by name."""

from __future__ import annotations

from src.config import Config
from src.models.bspline import AdaptiveBSplineEstimator, BSplineEstimator
from src.models.classifier import WorkloadEstimator
from src.models.kalman_filter import KalmanEstimator
from src.models.kosch_baseline import KoschEstimator

ESTIMATORS: dict[str, type[WorkloadEstimator]] = {
    cls.name: cls
    for cls in (KoschEstimator, KalmanEstimator, BSplineEstimator, AdaptiveBSplineEstimator)
}


def create_estimator(name: str, config: Config) -> WorkloadEstimator:
    """Create an untrained model from its name."""
    if name not in ESTIMATORS:
        raise ValueError(f"Unknown model '{name}'. Choose from: {', '.join(ESTIMATORS)}")
    return ESTIMATORS[name](config)
