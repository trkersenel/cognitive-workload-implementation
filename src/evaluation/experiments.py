"""Runs models through cross-validation and stores the results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from src.config import Config
from src.contracts import Trial
from src.evaluation.metrics import Metrics


class Protocol(str, Enum):
    """The two ways the paper trains and scores models."""

    PER_CONDITION = "per_condition"  # one model per trajectory and speed (Table 1)
    ALL_TRIALS = "all_trials"  # one model for all 357 trials (apparently Table 2)


@dataclass(frozen=True)
class ExperimentResult:
    """Result of one model under one protocol, with what is needed to reproduce it.

    Attributes:
        estimator: Name of the model.
        protocol: How trials were grouped for training.
        condition: Trajectory and speed such as "circular-fast", or None for all trials.
        pooled: Scores over the predictions of all held-out participants together.
        fold_mean: Scores computed per held-out participant, then averaged.
        baseline: Pooled scores of the majority baseline on the same trials.
        fold_accuracies: Accuracy of each fold, for the significance test.
        mean_inference_ms: Average time of one ``predict`` call.
        config_sha256: Hash of the configuration file that was used.
    """

    estimator: str
    protocol: Protocol
    condition: str | None
    pooled: Metrics
    fold_mean: Metrics
    baseline: Metrics
    fold_accuracies: tuple[float, ...]
    mean_inference_ms: float
    config_sha256: str


@dataclass(frozen=True)
class ModelComparison:
    """One-way ANOVA over the models and Tukey HSD p-values for each pair."""

    anova_p: float
    pairwise_p: dict[tuple[str, str], float]


def run_experiment(name: str, trials: Sequence[Trial], config: Config) -> list[ExperimentResult]:
    """Evaluate one model by leaving one participant out, once per protocol and condition."""
    raise NotImplementedError("Phase 2, M2")


def compare_models(results: Sequence[ExperimentResult]) -> ModelComparison:
    """Test whether the models' fold accuracies differ, as the paper does."""
    raise NotImplementedError("Phase 2, M4")


def save_results(results: Sequence[ExperimentResult], output_dir: Path) -> Path:
    """Write results as JSON and return the file path."""
    raise NotImplementedError("Phase 2, M2")
