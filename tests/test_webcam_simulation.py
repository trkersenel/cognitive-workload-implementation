"""The simulation behind the study plan, tested on synthetic trials."""

import re
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.contracts import GazeSegment, TargetSpeed, WorkloadEstimate, WorkloadLevel
from src.evaluation import webcam_simulation
from src.evaluation.live_models import live_config, path_range
from src.evaluation.webcam_simulation import (
    NONE,
    Disturbance,
    Scenario,
    add_speech,
    build_study_report,
    called_high,
    chance_of_success,
    judge_held_out,
    people_needed,
    planned_scenarios,
    share_weak_vertical,
    shrink_vertical,
)


@pytest.fixture
def slow_trials(make_trials):
    trials = make_trials(participants=4, n_samples=2300)
    return [trial for trial in trials if trial.speed is TargetSpeed.SLOW]


@pytest.fixture
def small_study(config):
    """The planned simulation with fewer repetitions."""
    settings = {"draws": 2, "speech_shifts": [0.4], "word_s": [0.4], "studies": 500}
    for key, value in settings.items():
        config = config.with_value(f"study.simulation.{key}", value)
    return live_config(config)


class SpyModel:
    """Remembers what it was trained on. Calls everything high whose first feature is above 0.5."""

    trained: list = []
    tested: list = []

    def fit_features(self, features, labels):
        self.seen = {window[1] for window in features}
        self.trained.extend(window[0] for window in features)

    def predict_features(self, window):
        assert window[1] not in self.seen, "The model knows this person"
        self.tested.append(window[0])
        return WorkloadEstimate(WorkloadLevel(int(window[0] > 0.5)), 0.0)


@pytest.fixture
def spy(monkeypatch):
    """Features are the share of the vertical movement and the number of the person."""

    def features(estimator, trial, scale, config):
        share = np.ptp(trial.gaze.xy[:, 1]) / np.ptp(scale[:, 1])
        return [np.array([share, trial.participant_id])] * 3

    monkeypatch.setattr(SpyModel, "trained", [])
    monkeypatch.setattr(SpyModel, "tested", [])
    monkeypatch.setattr(webcam_simulation, "window_features", features)
    monkeypatch.setattr(webcam_simulation, "create_estimator", lambda name, config: SpyModel())
    return SpyModel


def follow_perfectly(trials):
    return [
        replace(t, gaze=GazeSegment(t.gaze.timestamps_s, t.target_xy.copy(), t.gaze.space))
        for t in trials
    ]


def test_models_learn_from_other_people_and_from_undisturbed_gaze(slow_trials, small_study, spy):
    trials = follow_perfectly(slow_trials)
    scenario = Scenario("kalman", "published", 0.0, (NONE, Disturbance(vertical_share=0.4)))
    decisions = judge_held_out(scenario, trials, small_study)  # the spy checks the people
    assert np.allclose(spy.trained, 1, atol=0.01)
    assert set(np.round(spy.tested, 1)) == {1.0, 0.4}
    assert len(decisions) == 2 * len(trials)
    assert decisions.groupby("vertical_share")["called_high"].mean().to_dict() == {0.4: 0, 1.0: 1}


def test_only_the_requested_levels_are_tested(slow_trials, small_study, spy):
    scenario = Scenario("kalman", "published", 0.01, levels=(0, 3))
    decisions = judge_held_out(scenario, slow_trials, small_study)
    assert set(decisions["n_back"]) == {0, 3}
    assert len(spy.trained) == 3 * 3 * len(slow_trials)  # windows of each trial in three folds


def test_vertical_movement_shrinks_around_the_middle_of_the_path(slow_trials):
    trial = follow_perfectly(slow_trials)[0]
    changed = shrink_vertical(trial, 0.5)
    middle = path_range(trial)[:, 1].mean()
    expected = middle + 0.5 * (trial.target_xy[:, 1] - middle)
    np.testing.assert_allclose(changed.gaze.xy[:, 1], expected)
    np.testing.assert_array_equal(changed.gaze.xy[:, 0], trial.gaze.xy[:, 0])
    np.testing.assert_array_equal(changed.target_xy, trial.target_xy)


def test_speech_moves_the_gaze_down_once_per_digit(slow_trials):
    trial = slow_trials[0]
    changed = add_speech(trial, shift_px=100, first_s=1.0, interval_s=2.5, word_s=0.4)
    shift = changed.gaze.xy - trial.gaze.xy
    times = trial.gaze.timestamps_s - trial.gaze.timestamps_s[0]
    assert not shift[:, 0].any()
    speaking = shift[:, 1] > 1e-9
    assert np.count_nonzero(np.diff(speaking.astype(int)) == 1) == 4  # at 1, 3.5, 6 and 8.5 s
    assert times[speaking][0] == pytest.approx(1.0, abs=0.01)
    assert times[np.argmax(shift[:, 1])] % 2.5 == pytest.approx(1.2, abs=0.01)
    assert shift[:, 1].max() == pytest.approx(100, abs=0.1)
    assert shift[:, 1].min() >= 0


@pytest.mark.parametrize("answers_high", [0.5, 0.2, np.linspace(0, 1, 17)])
def test_guessing_rarely_succeeds(answers_high):
    """The probability of "high" may differ between people, but not between the conditions."""
    chance = np.broadcast_to(answers_high, 17).astype(float)
    rng = np.random.default_rng(1)
    for people in (5, 15):
        assert chance_of_success(chance, chance, people, 6, 1.0, 4000, rng) <= 0.05


def test_a_clear_difference_is_found_and_a_smaller_one_less_often():
    rng = np.random.default_rng(2)
    low, high = np.full(17, 0.2), np.full(17, 0.6)
    chances = [chance_of_success(low, high, 10, 6, effect, 4000, rng) for effect in (1, 0.5, 0)]
    assert chances[0] > 0.95 and chances[0] > chances[1] > 0.3 and chances[2] <= 0.05


def test_people_needed_for_a_difference():
    differences = 0.1 + 0.2 * np.array([-1, 1]) / np.sqrt(2)  # mean 0.1, standard deviation 0.2
    assert people_needed(differences) == 32  # (2.8 * 0.2 / 0.1) ** 2 = 31.4
    assert people_needed(np.array([-1.0, 1.0])) == np.inf


def test_limit_on_the_vertical_gaze_counts_each_workload(slow_trials, config):
    trials = [
        shrink_vertical(t, 1 if t.workload is WorkloadLevel.LOW else 0.2)
        for t in follow_perfectly(slow_trials)
    ]
    weak = share_weak_vertical(trials, live_config(config))
    assert weak == {WorkloadLevel.LOW: 0, WorkloadLevel.HIGH: 1}


def test_report_covers_everything_that_was_planned(slow_trials, small_study):
    scenarios = planned_scenarios(small_study)
    decisions = pd.concat(judge_held_out(s, slow_trials, small_study) for s in scenarios)
    text = build_study_report(decisions, share_weak_vertical(slow_trials, small_study), small_study)
    assert "nan" not in text
    for name in ("Kalman", "Kosch", "B-spline, trained threshold", "3-back minus 1-back"):
        assert name in text
    tables = re.findall(r"(?:^\|.*\n)+", text, flags=re.M)
    assert [len(table.splitlines()) - 2 for table in tables] == [6, 1, 4, 2, 4]
    for table in tables:
        assert len({line.count("|") for line in table.splitlines()}) == 1
    # Synthetic people follow the target worse with a task, and the model has to find that.
    undisturbed = decisions[(decisions["model"] == "kalman") & (decisions["speech_shift"] == 0)]
    undisturbed = undisturbed[undisturbed["vertical_share"] == 1]
    assert called_high(undisturbed, [3]).mean() > called_high(undisturbed, [0]).mean() + 0.3
