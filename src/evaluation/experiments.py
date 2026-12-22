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
        mean_inference_ms: Average time of one ``predict`` call.
        config_sha256: Hash of the configuration file that was used.
    """

    estimator: str
    metrics: Metrics
    baseline: Metrics
    per_condition: dict[str, Metrics]
    mean_inference_ms: float
    config_sha256: str


def run_experiment(name: str, trials: Sequence[Trial], config: Config) -> ExperimentResult:
    """Evaluate one model with leave-one-participant-out cross-validation."""
    raise NotImplementedError("Phase 2, M2")


def save_results(results: Sequence[ExperimentResult], output_dir: Path) -> Path:
    """Write results as JSON and return the file path."""
    raise NotImplementedError("Phase 2, M2")
