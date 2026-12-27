"""Classification metrics. MCC leads because about 86% of the trials are high workload."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import confusion_matrix

from src.contracts import FloatArray, WorkloadLevel


@dataclass(frozen=True)
class Metrics:
    """Scores of one model. HIGH is the positive class.

    A ratio whose denominator is zero is reported as 0, as scikit-learn does. For MCC this means
    that a model that always gives the same answer scores 0.
    """

    accuracy: float
    precision: float
    recall: float
    f1: float
    mcc: float
    balanced_accuracy: float


@dataclass(frozen=True)
class Confusion:
    """Counts with HIGH as the positive class."""

    tn: int
    fp: int
    fn: int
    tp: int


def count_confusion(y_true: Sequence[int], y_pred: Sequence[int]) -> Confusion:
    """Count correct and wrong decisions."""
    if len(y_true) != len(y_pred):
        raise ValueError(f"{len(y_true)} labels but {len(y_pred)} predictions")
    if len(y_true) == 0:
        raise ValueError("Cannot score an empty set of predictions")
    labels = [int(WorkloadLevel.LOW), int(WorkloadLevel.HIGH)]
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    return Confusion(int(tn), int(fp), int(fn), int(tp))


def metrics_from_confusion(c: Confusion) -> Metrics:
    """Compute all scores from the four counts."""

    def ratio(numerator: float, denominator: float) -> float:
        return numerator / denominator if denominator else 0.0

    recall = ratio(c.tp, c.tp + c.fn)
    specificity = ratio(c.tn, c.tn + c.fp)
    denominator = float(c.tp + c.fp) * (c.tp + c.fn) * (c.tn + c.fp) * (c.tn + c.fn)
    present = [r for r, n in ((recall, c.tp + c.fn), (specificity, c.tn + c.fp)) if n]
    return Metrics(
        accuracy=(c.tp + c.tn) / (c.tp + c.tn + c.fp + c.fn),
        precision=ratio(c.tp, c.tp + c.fp),
        recall=recall,
        f1=ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn),
        mcc=ratio(c.tp * c.tn - c.fp * c.fn, denominator**0.5),
        balanced_accuracy=sum(present) / len(present),
    )


def compute_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Metrics:
    """Compare predictions with labels."""
    return metrics_from_confusion(count_confusion(y_true, y_pred))


def majority_baseline(y_true: Sequence[int]) -> Metrics:
    """Score a classifier that always answers with the most frequent class.

    Every experiment reports it, since a model below it has learned nothing useful.
    """
    n_high = int(np.sum(np.asarray(y_true) == WorkloadLevel.HIGH))
    answer = WorkloadLevel.HIGH if 2 * n_high >= len(y_true) else WorkloadLevel.LOW
    return compute_metrics(y_true, [answer] * len(y_true))


def average(metrics: Sequence[Metrics]) -> Metrics:
    """Average each score, for example over cross-validation folds."""
    if not metrics:
        raise ValueError("Cannot average zero results")
    return Metrics(
        **{f.name: float(np.mean([getattr(m, f.name) for m in metrics])) for f in fields(Metrics)}
    )


def mean_interval(values: FloatArray, confidence: float = 0.95) -> tuple[FloatArray, FloatArray]:
    """Return the interval of a mean over people, from the t distribution.

    Args:
        values: One value per person along the last axis.
        confidence: Probability that such an interval contains the true mean.
    """
    values = np.asarray(values, dtype=np.float64)
    people = values.shape[-1]
    if people < 2:
        raise ValueError("An interval needs at least two people")
    error = values.std(axis=-1, ddof=1) / people**0.5
    half = student_t.ppf((1 + confidence) / 2, people - 1) * error
    mean = values.mean(axis=-1)
    return mean - half, mean + half
