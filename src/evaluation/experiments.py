"""Runs models through cross-validation and stores the results."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from src.config import Config
from src.contracts import Trial
from src.evaluation.metrics import Metrics


@dataclass(frozen=True)
class ExperimentResult:
    """Result of one model, with what is needed to reproduce it.

    Attributes:
        estimator: Name of the model.
        metrics: Scores over all held-out participants.
        baseline: Scores of the majority baseline on the same trials.
        per_condition: Scores by (trajectory, speed), keyed like "circular-fast".
        accuracy_by_participant: Accuracy on each held-out participant, for paired tests.
        mean_inference_ms: Average time of one ``predict`` call.
        config_sha256: Hash of the configuration file that was used.
    """

    estimator: str
    metrics: Metrics
    baseline: Metrics
    per_condition: dict[str, Metrics]
    accuracy_by_participant: dict[int, float]
    mean_inference_ms: float
    config_sha256: str


def run_experiment(name: str, trials: Sequence[Trial], config: Config) -> ExperimentResult:
    """Evaluate one model with leave-one-participant-out cross-validation."""
    raise NotImplementedError("Phase 2, M2")


def compare_models(first: ExperimentResult, second: ExperimentResult, test: str) -> float:
    """Return the p-value of a paired test on the participants' accuracies."""
    raise NotImplementedError("Phase 2, M3: the paper's test is not known yet")


def save_results(results: Sequence[ExperimentResult], output_dir: Path) -> Path:
    """Write results as JSON and return the file path."""
    raise NotImplementedError("Phase 2, M2")
