"""Classification metrics. MCC leads because about 86% of the trials are high workload."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from src.contracts import WorkloadLevel


@dataclass(frozen=True)
class Metrics:
    """Scores of one model. HIGH is the positive class."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    mcc: float


def compute_metrics(
    y_true: Sequence[WorkloadLevel], y_pred: Sequence[WorkloadLevel]
) -> Metrics:
    """Compare predictions with labels."""
    raise NotImplementedError("Phase 2, M2")


def majority_baseline(y_true: Sequence[WorkloadLevel]) -> Metrics:
    """Score a classifier that always answers with the most frequent class.

    Every experiment reports it, since a model below it has learned nothing useful.
    """
    raise NotImplementedError("Phase 2, M2")
