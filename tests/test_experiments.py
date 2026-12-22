import json

import numpy as np
import pandas as pd
import pytest

from src.contracts import TargetSpeed, WorkloadEstimate, WorkloadLevel
from src.evaluation import experiments
from src.evaluation.experiments import (
    ExperimentResult,
    Protocol,
    compare_models,
    group_trials,
    run_experiment,
    save_results,
)


def test_groups_match_the_two_tables_of_the_paper(make_trials):
    trials = make_trials(participants=17, n_samples=10)
    groups = dict(group_trials(trials, Protocol.PER_CONDITION, share_baseline=True))
    assert len(groups) == 6
    assert all(len(group) == 17 * 4 for group in groups.values())
    assert all(sum(t.n_back == 0 for t in group) == 17 for group in groups.values())
    everything = dict(group_trials(trials, Protocol.ALL_TRIALS, share_baseline=True))
    assert len(everything[None]) == 357


def test_fast_conditions_have_no_low_class_of_their_own(make_trials):
    groups = dict(group_trials(make_trials(1), Protocol.PER_CONDITION, share_baseline=False))
    assert {t.n_back for t in groups["circular-fast"]} == {1, 2, 3}
    assert {t.speed for t in groups["circular-fast"]} == {TargetSpeed.FAST}


def test_training_never_sees_the_held_out_participant(config, make_trials, monkeypatch):
    """Features carry the participant number, so any overlap would be visible."""

    class Spy:
        seen = []

        def __init__(self, config):
            self.train = None

        def extract_features(self, gaze, target_xy=None):
            return np.array([owner[id(gaze)]])

        def fit_features(self, features, labels):
            self.train = {int(f[0]) for f in features}

        def predict_features(self, features):
            Spy.seen.append((int(features[0]), frozenset(self.train)))
            return WorkloadEstimate(WorkloadLevel.HIGH, 1.0)

    trials = make_trials(participants=4, n_samples=10)
    owner = {id(t.gaze): t.participant_id for t in trials}
    monkeypatch.setattr(experiments, "create_estimator", lambda name, config: Spy(config))
    run_experiment("spy", trials, config)
    assert Spy.seen and all(tested not in train for tested, train in Spy.seen)
    assert all(train == {1, 2, 3, 4} - {tested} for tested, train in Spy.seen)


def test_kosch_experiment_end_to_end(config, make_trials, tmp_path):
    trials = make_trials(participants=4)
    results = run_experiment("kosch", trials, config)
    assert [r.protocol for r in results] == [Protocol.PER_CONDITION] * 6 + [Protocol.ALL_TRIALS]
    overall = results[-1]
    assert len(overall.predictions) == len(trials)
    assert overall.pooled.mcc > 0.8
    assert overall.baseline.mcc == 0
    assert set(overall.per_participant) == {1, 2, 3, 4}
    assert overall.mean_inference_ms > 0

    path = save_results(results, tmp_path / "out")
    summary = json.loads(path.read_text())
    assert len(summary) == 7
    assert summary[-1]["pooled"]["mcc"] == pytest.approx(overall.pooled.mcc)
    saved = pd.read_csv(tmp_path / "out" / "predictions.csv")
    assert len(saved) == sum(len(r.predictions) for r in results)


def test_results_are_reproducible(config, make_trials):
    trials = make_trials(participants=3)
    first, second = (run_experiment("kosch", trials, config)[-1] for _ in range(2))
    pd.testing.assert_series_equal(first.predictions["score"], second.predictions["score"])
    assert first.config_sha256 == second.config_sha256


def test_pooled_and_fold_scores_are_different_aggregations():
    predictions = pd.DataFrame(
        {
            "participant": [1, 1, 2, 2],
            "actual": [0, 1, 0, 1],
            "predicted": [0, 1, 1, 1],
            "inference_ms": 1.0,
        }
    )
    result = ExperimentResult("x", Protocol.ALL_TRIALS, None, predictions, "")
    assert result.fold_mean.mcc == pytest.approx(0.5)
    assert result.pooled.mcc == pytest.approx(1 / np.sqrt(3))


def make_result(name, wrong_per_participant):
    rows = [
        {"participant": p, "actual": i % 2, "predicted": (i % 2) ^ (i < wrong), "inference_ms": 1}
        for p, wrong in enumerate(wrong_per_participant)
        for i in range(20)
    ]
    return ExperimentResult(name, Protocol.ALL_TRIALS, None, pd.DataFrame(rows), "")


def test_model_comparison_finds_the_model_that_differs():
    good, similar, bad = (
        make_result("good", [1, 2, 1, 2, 1, 2]),
        make_result("similar", [2, 1, 2, 1, 2, 1]),
        make_result("bad", [9, 8, 9, 8, 9, 8]),
    )
    comparison = compare_models([good, similar, bad])
    assert comparison.anova_p < 0.001
    assert comparison.pairwise_p["good", "bad"] < 0.001
    assert comparison.pairwise_p["good", "similar"] > 0.5
