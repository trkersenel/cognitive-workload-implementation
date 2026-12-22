from dataclasses import replace

import numpy as np
import pytest

from src.contracts import GazeSegment, WorkloadLevel
from src.models.classifier import build_svm
from src.models.kosch_baseline import KoschEstimator


def test_features_are_the_smoothed_distance_in_units_of_the_target_range(config, make_trials):
    trial = make_trials(participants=1, n_samples=6000)[0]
    width, height = np.ptp(trial.target_xy, axis=0)
    shifted = GazeSegment(
        trial.gaze.timestamps_s, trial.target_xy + [0.3 * width, 0.4 * height], trial.gaze.space
    )
    features = KoschEstimator(config).extract_features(shifted, trial.target_xy)
    assert features.shape == (6000,)
    np.testing.assert_allclose(features, 0.5)


def test_model_learns_from_other_participants(config, make_trials):
    trials = make_trials(participants=4)
    train = [t for t in trials if t.participant_id != 4]
    test = [t for t in trials if t.participant_id == 4]
    model = KoschEstimator(config)
    model.fit(train)
    estimates = [model.predict(t.gaze, t.target_xy) for t in test]
    assert [e.level for e in estimates] == [t.workload for t in test]
    assert all((e.score > 0) == (e.level is WorkloadLevel.HIGH) for e in estimates)


def test_model_needs_the_target_training_and_both_classes(config, make_trials):
    trials = make_trials(participants=1)
    model = KoschEstimator(config)
    with pytest.raises(ValueError, match="target"):
        model.predict(trials[0].gaze)
    with pytest.raises(RuntimeError, match="fit"):
        model.predict(trials[0].gaze, trials[0].target_xy)
    with pytest.raises(ValueError, match="both"):
        model.fit([t for t in trials if t.n_back > 0])


def test_unfilled_gaps_are_rejected(config, make_trials):
    trial = make_trials(participants=1)[0]
    xy = trial.gaze.xy.copy()
    xy[10] = np.nan
    broken = replace(trial, gaze=GazeSegment(trial.gaze.timestamps_s, xy, trial.gaze.space))
    with pytest.raises(ValueError, match="NaN"):
        KoschEstimator(config).extract_features(broken.gaze, broken.target_xy)


def test_smote_and_scaling_only_act_during_training():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 1, (8, 2)), rng.normal(3, 1, (40, 2))])
    y = np.array([0] * 8 + [1] * 40)
    pipeline = build_svm("linear", 1.0, standardize=True, seed=0, smote_neighbors=5).fit(x, y)
    np.testing.assert_allclose(pipeline.named_steps["scale"].mean_, x.mean(axis=0))
    assert list(pipeline.named_steps["smote"].sampling_strategy_.values()) == [32]
    assert len(pipeline.predict(x[:3])) == 3
