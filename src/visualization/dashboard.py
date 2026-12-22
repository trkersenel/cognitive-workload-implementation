"""Result figures and a minimal live overlay."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from src.contracts import WorkloadEstimate
from src.evaluation.experiments import ExperimentResult


def plot_model_comparison(results: Sequence[ExperimentResult], output_path: Path) -> None:
    """Save a figure comparing the models' MCC with the majority baseline."""
    raise NotImplementedError("Phase 2, M4")


def draw_overlay(
    image: NDArray[np.uint8], estimate: WorkloadEstimate | None
) -> NDArray[np.uint8]:
    """Return a copy of a camera image with the current workload estimate on it."""
    raise NotImplementedError("Phase 2, M6")
