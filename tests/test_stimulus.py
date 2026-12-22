import numpy as np
import pytest

from src.stimulus import create_stimulus
from src.synchronization import TargetTrack, estimate_lag

SCREEN = np.array([1680, 1050])


def path_px(config, shape, speed, seconds=26.0, step=0.01):
    return create_stimulus(config, shape, speed).position(np.arange(0, seconds, step)) * SCREEN


@pytest.mark.parametrize("speed", ["slow", "fast", 300])
@pytest.mark.parametrize("shape", ["circular", "rectangular", "sinusoidal"])
def test_target_moves_continuously_and_stays_on_the_screen(config, shape, speed):
    path = path_px(config, shape, speed)
    assert np.all(path >= -1e-9) and np.all(path <= SCREEN + 2)
    steps = np.linalg.norm(np.diff(path, axis=0), axis=1)
    assert steps.min() > 0 and steps.max() < 30


def test_circle_has_the_configured_size_and_speed(config):
    path = path_px(config, "circular", "slow")
    np.testing.assert_allclose(np.linalg.norm(path - (815, 500), axis=1), 500)
    speed = np.linalg.norm(np.diff(path, axis=0), axis=1) / 0.01
    np.testing.assert_allclose(speed, 659, rtol=1e-3)


def test_rectangle_runs_clockwise_through_its_corners(config):
    stimulus = create_stimulus(config, "rectangular", "slow")
    np.testing.assert_allclose(stimulus.position(0.0) * SCREEN, (150, 100))
    np.testing.assert_allclose(stimulus.position(1380 / 450) * SCREEN, (1530, 100), atol=1e-6)
    quarter = 1380 / 450 + 850 / (450 * 0.57)
    np.testing.assert_allclose(stimulus.position(quarter) * SCREEN, (1530, 950), atol=1e-6)


def test_sine_turns_around_at_the_right_edge(config):
    path = path_px(config, "sinusoidal", "slow")
    turn = np.argmax(path[:, 0])
    assert path[turn, 0] == pytest.approx(1682, abs=1) and turn * 0.01 == pytest.approx(18.1, abs=0.1)
    assert path[:, 1].min() == pytest.approx(325, abs=1)
    assert path[:, 1].max() == pytest.approx(725, abs=1)


def test_extent_covers_only_the_part_that_was_shown(config):
    stimulus = create_stimulus(config, "sinusoidal", "slow")
    np.testing.assert_allclose(stimulus.extent(26.0) * SCREEN, [(154, 325), (1682, 725)], atol=1)
    assert stimulus.extent(5.0)[1, 0] * 1680 < 600


@pytest.mark.parametrize("speed", [0, -3])
def test_target_must_move(config, speed):
    with pytest.raises(ValueError, match="positive"):
        create_stimulus(config, "circular", speed)


def test_target_is_read_at_the_time_of_the_gaze_sample():
    track = TargetTrack(max_gap_s=0.1)
    for step in range(5):
        track.add(10 + step / 60, step * 0.1, 1 - step * 0.1)
    assert track.at(10 + 1.5 / 60) == (pytest.approx(0.15), pytest.approx(0.85))
    assert track.at(10 + 2 / 60) == (0.2, 0.8)
    assert track.at(10.0) == (0.0, 1.0)
    # Never extrapolated.
    assert np.isnan(track.at(9.99)).all() and np.isnan(track.at(10.2)).all()


def test_target_is_unknown_while_the_display_stood_still():
    track = TargetTrack(max_gap_s=0.1)
    track.add(0.0, 0, 0)
    track.add(0.5, 1, 1)
    assert np.isnan(track.at(0.25)).all()
    assert np.isnan(TargetTrack().at(1.0)).all()
    with pytest.raises(ValueError, match="increasing"):
        track.add(0.5, 1, 1)


@pytest.mark.parametrize("lag", [0.0, 0.12, 0.3])
@pytest.mark.parametrize("shape", ["circular", "sinusoidal"])
def test_known_lag_is_found(config, shape, lag):
    stimulus = create_stimulus(config, shape, "slow")
    times = np.arange(0, 20, 1 / 30)
    gaze = stimulus.position(np.maximum(times - lag, 0))
    gaze[50:60] = np.nan
    gaze = gaze + np.random.default_rng(0).normal(0, 0.02, gaze.shape)
    assert estimate_lag(times, gaze, stimulus.position(times)) == pytest.approx(lag, abs=0.03)


def test_gaze_that_ignores_the_target_has_no_lag(config):
    times = np.arange(0, 20, 1 / 30)
    gaze = np.random.default_rng(0).normal(0.5, 0.1, (len(times), 2))
    target = create_stimulus(config, "circular", "slow").position(times)
    assert np.isnan(estimate_lag(times, gaze, target))
    assert np.isnan(estimate_lag(times, np.full_like(gaze, np.nan), target))
