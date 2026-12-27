"""Checks that explain a score: what a model could have learned besides workload.

The dataset contains two cues that reveal the label without measuring pursuit quality:

* Signal loss. Many high workload recordings end with up to two seconds without gaze.
* Target speed. 0-back trials exist only at the slow speed, so in the "fast" conditions every low
  workload trial is slow and every high workload trial is fast.

The controls keep the whole pipeline and remove the information about workload. A score above zero
must then come from the cue. The remaining checks change one assumption at a time.

Two more cues cannot be removed, because they hold for every single trial: people were silent and at the
start of a session in all low workload trials. ``src.evaluation.report`` therefore compares only trials with a
task, by difficulty and by position.
"""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import Config, load_config
from src.contracts import GazeSegment, TargetSpeed, TrajectoryType, Trial
from src.data.loader import Clock, load_dataset
from src.data.preprocessing import MissingSamples, preprocess, read_variant
from src.evaluation.experiments import Protocol, run_experiment
from src.evaluation.metrics import Metrics, compute_metrics


def perfect_pursuit(trials: Sequence[Trial]) -> list[Trial]:
    """Replace every recorded gaze sample by the target position and keep the lost samples.

    Use it on loaded trials, before ``preprocess``. All participants then follow the target
    perfectly, and trials differ only in when the tracker lost the eyes.
    """
    result = []
    for trial in trials:
        xy = np.where(np.isnan(trial.gaze.xy), np.nan, trial.target_xy)
        gaze = GazeSegment(trial.gaze.timestamps_s, xy, trial.gaze.space)
        result.append(replace(trial, gaze=gaze))
    return result


def speed_instead_of_workload(trials: Sequence[Trial], n_back: int) -> list[Trial]:
    """Build the fast conditions with a low class that also had a secondary task.

    The slow trials of the given n-back level take the place of the 0-back trials and are labelled
    low. Both classes now worked on the task, and only the speed differs as it does in the
    original fast conditions.
    """
    if n_back not in (1, 2, 3):
        raise ValueError("The substitute must be a trial with a secondary task")
    substitutes = [
        replace(trial, n_back=0)
        for trial in trials
        if trial.speed is TargetSpeed.SLOW and trial.n_back == n_back
    ]
    return substitutes + [trial for trial in trials if trial.speed is TargetSpeed.FAST]


@dataclass(frozen=True)
class Check:
    """One experiment of the diagnosis: a dataset variant, one change, and the models to run.

    Attributes:
        question: Group of checks this one belongs to.
        change: What differs from the unchanged experiment.
        variant: Name of the dataset variant to start from.
        models: Models to evaluate.
        variant_changes: Fields of ``Variant`` to replace.
        config_changes: Configuration values to replace.
        control: ``perfect_pursuit``, ``speed_1`` to ``speed_3``, or empty.
    """

    question: str
    change: str
    variant: str
    models: tuple[str, ...]
    variant_changes: dict[str, Any] = field(default_factory=dict)
    config_changes: dict[str, Any] = field(default_factory=dict)
    control: str = ""


ALL_MODELS = ("kosch", "kalman", "bspline", "bspline_adaptive")
SPLINES = ("bspline", "bspline_adaptive")
VARIANTS = ("as_published", "controlled")
FITTED = {"bspline.threshold_source": "training"}

ALTERNATIVES: dict[tuple[str, ...], dict[str, list[Any]]] = {
    ("kosch",): {
        "preprocessing.moving_average_edges": ["zero_padded", "drop"],
        "kosch.svm_c": [0.01, 100.0],
        "kosch.standardize": [True],
    },
    ("kalman",): {
        "kalman.normalization": ["screen"],
        "kalman.state_model": ["constant_position"],
        "kalman.process_noise": [0.1, 10.0],
        "kalman.measurement_noise": [0.003, 0.03],
        "kalman.smooth_distance": [True],
        "kalman.svm_kernel": ["rbf"],
        "kalman.svm_c": [0.1, 10.0],
        "kalman.standardize": [False],
        "kalman.smote_neighbors": [3],
        "random_seed": [0, 1],
    },
    SPLINES: {
        "bspline.normalization": ["screen"],
        "bspline.segment_s": [0.5, 2.0, 4.0],
        "bspline.n_interior_knots": [1, 2, 9],
        "bspline.trial_aggregation": ["mean_deviation"],
        "bspline.adaptive.absolute_correlation": [True],
    },
}


def planned_checks() -> list[Check]:
    """List every check. None of them is used to choose a parameter."""
    checks = [Check("artifacts", "none", v, ALL_MODELS, {}, FITTED) for v in VARIANTS]
    for change, changes in {
        "match by timestamps": {"clock": Clock.TIMESTAMPS},
        "interpolate lost samples": {"missing_samples": MissingSamples.INTERPOLATE},
        "drop the last 2 s": {"discard_ending_s": 2.0},
        "drop 2 s more at the start": {"discard_onset_s": 4.0},
    }.items():
        checks.append(Check("artifacts", change, "as_published", ALL_MODELS, changes, FITTED))
    checks.append(
        Check(
            "artifacts",
            "perfect pursuit, real signal loss",
            "as_published",
            ALL_MODELS,
            {},
            FITTED,
            "perfect_pursuit",
        )
    )
    for variant in VARIANTS:
        for n_back in (1, 2, 3):
            change = f"low class = slow {n_back}-back"
            control = f"speed_{n_back}"
            checks.append(Check("speed", change, variant, ALL_MODELS, {}, FITTED, control))
    # Alternatives to the assumptions, on the variant that is compared with the paper.
    for models, keys in ALTERNATIVES.items():
        checks.append(Check("sensitivity", "none", "as_published", models))
        for key, values in keys.items():
            for value in values:
                change = f"{key} = {value}"
                checks.append(
                    Check("sensitivity", change, "as_published", models, {}, {key: value})
                )
    for change, changes in {
        "keep the first 24 s instead of the last": {
            "discard_onset_s": 0.0,
            "discard_ending_s": 2.0,
        },
        "keep all 26 s": {"discard_onset_s": 0.0},
    }.items():
        checks.append(Check("sensitivity", change, "as_published", ("kosch",), changes))
    return checks


def signal_loss_rule(trials: Sequence[Trial]) -> Metrics:
    """Score the rule "HIGH if the eyes are lost for most of the last second".

    It never looks at a gaze position. Use it on loaded trials, before ``preprocess``.
    """
    last_second = [t.gaze.timestamps_s > t.gaze.timestamps_s[-1] - 1 for t in trials]
    lost = [np.isnan(t.gaze.xy[rows]).any(axis=1).mean() for t, rows in zip(trials, last_second)]
    return compute_metrics([t.workload for t in trials], [int(share > 0.5) for share in lost])


@lru_cache(maxsize=2)
def _loaded(raw_dir: Path, clock: Clock) -> list[Trial]:
    return load_dataset(raw_dir, load_config(), clock)


def run_check(check: Check, raw_dir: Path, config: Config) -> list[dict[str, Any]]:
    """Run one check and return one row per model and condition."""
    variant = replace(read_variant(check.variant, config), **check.variant_changes)
    for key, value in check.config_changes.items():
        config = config.with_value(key, value)
    trials: Sequence[Trial] = _loaded(raw_dir, variant.clock)
    if check.control == "perfect_pursuit":
        trials = perfect_pursuit(trials)
    trials = preprocess(trials, variant)
    conditions = None
    if check.control.startswith("speed_"):
        trials = speed_instead_of_workload(trials, int(check.control[-1]))
        conditions = [f"{t.value}-{TargetSpeed.FAST.value}" for t in TrajectoryType]
        config = config.with_value("evaluation.protocols", [Protocol.PER_CONDITION.value])
    elif check.question == "sensitivity" and check.models != ("kosch",):
        config = config.with_value("evaluation.protocols", [Protocol.ALL_TRIALS.value])
    return [
        {
            "question": check.question,
            "change": check.change,
            "variant": check.variant,
            "estimator": result.estimator,
            "condition": result.condition or "all",
            **asdict(result.fold_mean),
        }
        for model in check.models
        for result in run_experiment(model, trials, config, conditions)
    ]


def run_diagnostics(raw_dir: Path, config: Config, workers: int = 4) -> pd.DataFrame:
    """Run all planned checks in parallel processes. Takes about one minute."""
    run = partial(run_check, raw_dir=raw_dir, config=config)
    # One math thread per process. More would only compete for the same cores.
    with ProcessPoolExecutor(workers, initializer=threadpool_limits, initargs=(1,)) as pool:
        rows = [row for rows in pool.map(run, planned_checks()) for row in rows]
    rule = signal_loss_rule(load_dataset(raw_dir, config, Clock.ROWS))
    rows.append({"question": "rule", "change": "last second lost", **asdict(rule)})
    return pd.DataFrame(rows)
