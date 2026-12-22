import time

import numpy as np
import pytest

from src.contracts import CoordinateSpace, GazeSegment
from src.models.kalman_filter import INITIAL_VELOCITY_STD, GazeKalmanFilter, KalmanEstimator


def segment(xy, dt=1 / 250):
    return GazeSegment(np.arange(len(xy)) * dt, np.asarray(xy, float), CoordinateSpace.NORMALIZED)


def textbook_filter(gaze, q, r):
    """The same model written with full matrices, as an independent reference."""
    h = np.array([[1.0, 0.0]])
    states = np.array([[gaze.xy[0, 0], 0.0], [gaze.xy[0, 1], 0.0]]).T
    p = np.diag([r**2, INITIAL_VELOCITY_STD**2])
    predicted = [gaze.xy[0]]
    for dt, measured in zip(np.diff(gaze.timestamps_s), gaze.xy[1:]):
        f = np.array([[1, dt], [0, 1]])
        noise = q**2 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
        states, p = f @ states, f @ p @ f.T + noise
        predicted.append(states[0].copy())
        gain = p @ h.T / (h @ p @ h.T + r**2)
        states = states + gain @ (measured[None] - h @ states)
        p = (np.eye(2) - gain @ h) @ p
    return np.array(predicted)


def test_filter_matches_the_textbook_equations_with_uneven_time_steps():
    rng = np.random.default_rng(0)
    times = np.cumsum(rng.uniform(0.002, 0.05, 400))
    xy = np.cumsum(rng.normal(0, 0.01, (400, 2)), axis=0)
    gaze = GazeSegment(times, xy, CoordinateSpace.NORMALIZED)
    np.testing.assert_allclose(
        GazeKalmanFilter("constant_velocity", 1.0, 0.01).reference_path(gaze),
        textbook_filter(gaze, 1.0, 0.01),
        atol=1e-10,
    )


def test_prediction_uses_only_the_past():
    xy = np.random.default_rng(1).random((100, 2))
    changed = xy.copy()
    changed[60:] += 5
    kalman = GazeKalmanFilter("constant_velocity", 1.0, 0.01)
    before, after = (kalman.reference_path(segment(path)) for path in (xy, changed))
    np.testing.assert_array_equal(before[:61], after[:61])
    assert not np.allclose(before[61:], after[61:])


def test_uniform_motion_is_predicted_and_a_jump_is_not():
    t = np.arange(1000) / 250
    xy = np.column_stack([0.3 * t, 0.5 - 0.1 * t])
    error = np.linalg.norm(
        xy - GazeKalmanFilter("constant_velocity", 1.0, 0.01).reference_path(segment(xy)), axis=1
    )
    assert error[500:].max() < 1e-4
    xy[700:] += 0.2
    error = np.linalg.norm(
        xy - GazeKalmanFilter("constant_velocity", 1.0, 0.01).reference_path(segment(xy)), axis=1
    )
    assert error[700] == pytest.approx(0.2 * np.sqrt(2), rel=0.01)


def test_constant_position_model_lags_behind_motion():
    xy = np.column_stack([0.3 * np.arange(500) / 250, np.zeros(500)])
    walk = GazeKalmanFilter("constant_position", 0.1, 0.01).reference_path(segment(xy))
    assert np.all(walk[100:, 0] < xy[100:, 0])


@pytest.mark.parametrize("q, r", [(1e-6, 1.0), (1e4, 1e-6), (1.0, 0.01)])
def test_filter_stays_finite_for_extreme_noise_and_long_input(q, r):
    xy = np.random.default_rng(2).normal(0, 1, (20000, 2))
    path = GazeKalmanFilter("constant_velocity", q, r).reference_path(segment(xy))
    assert np.isfinite(path).all() and np.abs(path).max() < 100


def test_invalid_settings_and_gaps_are_rejected():
    with pytest.raises(ValueError, match="state model"):
        GazeKalmanFilter("jerk", 1, 1)
    with pytest.raises(ValueError, match="positive"):
        GazeKalmanFilter("constant_velocity", 0, 1)
    with pytest.raises(ValueError, match="NaN"):
        GazeKalmanFilter("constant_velocity", 1, 1).reference_path(segment([[0, 0], [np.nan, 0]]))


def test_estimator_learns_three_statistics(config, make_trials):
    trials = make_trials(participants=4)
    model = KalmanEstimator(config)
    assert model.extract_features(trials[0].gaze, trials[0].target_xy).shape == (3,)
    model.fit([t for t in trials if t.participant_id != 4])
    test = [t for t in trials if t.participant_id == 4]
    assert [model.predict(t.gaze, t.target_xy).level for t in test] == [t.workload for t in test]


def test_estimator_works_without_a_target(config, make_trials):
    trials = make_trials(participants=2)
    model = KalmanEstimator(config.with_value("kalman.normalization", "screen"))
    model.fit(trials)
    model.predict(trials[0].gaze)
    with pytest.raises(ValueError, match="needs the target"):
        KalmanEstimator(config).extract_features(trials[0].gaze)


def test_one_second_of_gaze_is_filtered_faster_than_real_time():
    gaze = segment(np.random.default_rng(3).random((250, 2)))
    kalman = GazeKalmanFilter("constant_velocity", 1.0, 0.01)
    start = time.perf_counter()
    for _ in range(20):
        kalman.reference_path(gaze)
    assert (time.perf_counter() - start) / 20 < 0.1
