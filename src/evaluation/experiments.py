"""Runs models through cross-validation and stores the results."""

from __future__ import annotations

import json
import time
from collections.abc import Collection, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from enum import Enum
from itertools import combinations
from pathlib import Path

import pandas as pd
from scipy.stats import f_oneway, tukey_hsd

from src.config import Config
from src.contracts import TargetSpeed, TrajectoryType, Trial
from src.evaluation.cross_validation import leave_one_participant_out
from src.evaluation.metrics import (
    Confusion,
    Metrics,
    average,
    compute_metrics,
    count_confusion,
    majority_baseline,
)
from src.models import create_estimator


class Protocol(str, Enum):
    """The two ways the paper trains and scores models."""

    PER_CONDITION = "per_condition"  # one model per trajectory and speed (Table 1)
    ALL_TRIALS = "all_trials"  # one model for all 357 trials (apparently Table 2)


@dataclass(frozen=True, eq=False)
class ExperimentResult:
    """Every held-out prediction of one model under one protocol. All scores follow from these.

    Attributes:
        estimator: Name of the model.
        protocol: How trials were grouped for training.
        condition: Trajectory and speed such as "circular-fast", or None for all trials.
        predictions: One row per held-out trial with the columns participant, trajectory, speed,
            n_back, actual, predicted, score and inference_ms.
        config_sha256: Hash of the configuration that was used.
    """

    estimator: str
    protocol: Protocol
    condition: str | None
    predictions: pd.DataFrame
    config_sha256: str

    @property
    def confusion(self) -> Confusion:
        """Counts over all held-out participants together."""
        return count_confusion(self.predictions["actual"], self.predictions["predicted"])

    @property
    def pooled(self) -> Metrics:
        """Scores over the predictions of all held-out participants together."""
        return compute_metrics(self.predictions["actual"], self.predictions["predicted"])

    @property
    def baseline(self) -> Metrics:
        """Pooled scores of the majority baseline on the same trials."""
        return majority_baseline(self.predictions["actual"])

    @property
    def per_participant(self) -> dict[int, Metrics]:
        """Scores of each fold."""
        return {
            int(participant): compute_metrics(rows["actual"], rows["predicted"])
            for participant, rows in self.predictions.groupby("participant")
        }

    @property
    def fold_mean(self) -> Metrics:
        """Scores computed per held-out participant, then averaged."""
        return average(list(self.per_participant.values()))

    @property
    def mean_inference_ms(self) -> float:
        """Average time to classify one trial, from preprocessed gaze to the decision."""
        return float(self.predictions["inference_ms"].mean())

    def summary(self) -> dict[str, object]:
        """Everything except the single predictions, ready for JSON."""
        return {
            "estimator": self.estimator,
            "protocol": self.protocol.value,
            "condition": self.condition,
            "trials": len(self.predictions),
            "confusion": asdict(self.confusion),
            "pooled": asdict(self.pooled),
            "fold_mean": asdict(self.fold_mean),
            "baseline": asdict(self.baseline),
            "mean_inference_ms": self.mean_inference_ms,
            "config_sha256": self.config_sha256,
        }


@dataclass(frozen=True)
class ModelComparison:
    """One-way ANOVA over the models and Tukey HSD p-values for each pair."""

    anova_p: float
    pairwise_p: dict[tuple[str, str], float]


def group_trials(
    trials: Sequence[Trial], protocol: Protocol, share_baseline: bool
) -> Iterator[tuple[str | None, list[Trial]]]:
    """Yield the groups of trials that get their own model.

    0-back trials exist only at the slow speed. With ``share_baseline`` they also serve as the low
    class of the fast conditions, which otherwise could not be trained at all.
    """
    if protocol is Protocol.ALL_TRIALS:
        yield None, list(trials)
        return
    for trajectory in TrajectoryType:
        for speed in TargetSpeed:
            yield f"{trajectory.value}-{speed.value}", [
                trial
                for trial in trials
                if trial.trajectory is trajectory
                and (trial.speed is speed or (share_baseline and trial.n_back == 0))
            ]


def run_experiment(
    name: str,
    trials: Sequence[Trial],
    config: Config,
    conditions: Collection[str] | None = None,
) -> list[ExperimentResult]:
    """Evaluate one model by leaving one participant out, once per protocol and condition.

    Args:
        name: Model name.
        trials: Preprocessed trials.
        config: Model and evaluation settings.
        conditions: Restrict the per-condition protocol to these, such as "circular-fast".
    """
    estimator = create_estimator(name, config)
    # Extraction sees one trial at a time and learns nothing, so sharing it across folds is safe.
    features, extraction_ms = {}, {}
    for trial in trials:
        start = time.perf_counter()
        features[id(trial)] = estimator.extract_features(trial.gaze, trial.target_xy)
        extraction_ms[id(trial)] = 1000 * (time.perf_counter() - start)

    results = []
    for protocol in map(Protocol, config.get("evaluation.protocols")):
        groups = group_trials(
            trials, protocol, config.get("evaluation.share_baseline_across_speeds")
        )
        for condition, group in groups:
            if conditions is not None and condition not in conditions:
                continue
            rows = []
            for fold in leave_one_participant_out(group):
                model = create_estimator(name, config)
                model.fit_features(
                    [features[id(t)] for t in fold.train], [t.workload for t in fold.train]
                )
                for trial in fold.test:
                    start = time.perf_counter()
                    estimate = model.predict_features(features[id(trial)])
                    decision_ms = 1000 * (time.perf_counter() - start)
                    rows.append(
                        {
                            "participant": trial.participant_id,
                            "trajectory": trial.trajectory.value,
                            "speed": trial.speed.value,
                            "n_back": trial.n_back,
                            "actual": int(trial.workload),
                            "predicted": int(estimate.level),
                            "score": estimate.score,
                            "inference_ms": extraction_ms[id(trial)] + decision_ms,
                        }
                    )
            results.append(
                ExperimentResult(name, protocol, condition, pd.DataFrame(rows), config.sha256())
            )
    return results


def run_models(
    names: Sequence[str], trials: Sequence[Trial], config: Config
) -> list[ExperimentResult]:
    """Evaluate several models. B-spline models run twice.

    The second run, named ``..._trained``, fits the thresholds on the training folds instead of
    using the published values, which may have been chosen on the test data.
    """
    results = []
    for name in names:
        results += run_experiment(name, trials, config)
        if name.startswith("bspline"):
            trained = config.with_value("bspline.threshold_source", "training")
            results += [
                replace(result, estimator=f"{name}_trained")
                for result in run_experiment(name, trials, trained)
            ]
    return results


def compare_models(results: Sequence[ExperimentResult]) -> ModelComparison:
    """Test whether the models' fold accuracies differ, as the paper does.

    The paper reports five folds, which does not fit leave-one-participant-out. This uses one
    accuracy per participant. All models are scored on the same participants, so the independence
    the test assumes does not hold. Read the p-values as a rough guide.
    """
    samples = [[m.accuracy for m in result.per_participant.values()] for result in results]
    names = [result.estimator for result in results]
    pairwise = tukey_hsd(*samples).pvalue
    return ModelComparison(
        anova_p=float(f_oneway(*samples).pvalue),
        pairwise_p={
            (names[i], names[j]): float(pairwise[i, j])
            for i, j in combinations(range(len(names)), 2)
        },
    )


def save_results(results: Sequence[ExperimentResult], output_dir: Path) -> Path:
    """Write a JSON summary and all single predictions. Returns the path of the summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    tables = [
        r.predictions.assign(
            estimator=r.estimator, protocol=r.protocol.value, condition=r.condition or "all"
        )
        for r in results
    ]
    pd.concat(tables).to_csv(output_dir / "predictions.csv", index=False, float_format="%.6g")
    path = output_dir / "summary.json"
    path.write_text(json.dumps([r.summary() for r in results], indent=2), encoding="utf-8")
    return path


def load_results(output_dir: Path) -> list[ExperimentResult]:
    """Read what ``save_results`` wrote."""
    summaries = json.loads((output_dir / "summary.json").read_text(encoding="utf-8"))
    table = pd.read_csv(output_dir / "predictions.csv")
    keys = ["estimator", "protocol", "condition"]
    groups = {key: rows.drop(columns=keys) for key, rows in table.groupby(keys)}
    return [
        ExperimentResult(
            s["estimator"],
            Protocol(s["protocol"]),
            s["condition"],
            groups[s["estimator"], s["protocol"], s["condition"] or "all"].reset_index(drop=True),
            s["config_sha256"],
        )
        for s in summaries
    ]
