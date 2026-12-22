"""Checks of the live path against the real recordings and the prepared live models.

Skipped until ``download`` and ``train-live`` have run.
"""

import numpy as np
import pandas as pd
import pytest

from src.config import PROJECT_ROOT, load_config
from src.contracts import CoordinateSpace, GazeSample, GazeSegment
from src.evaluation.live_models import (
    LiveModelError,
    extract_window_features,
    load_live_models,
    load_validation,
)
from src.eye_tracking.feeds import SimulatedFeed
from src.realtime import SampleWindow
from src.stimulus import create_stimulus

CONFIG = load_config()
RAW_DIR = PROJECT_ROOT / CONFIG.get("paths.raw_data")
LIVE_MODELS = PROJECT_ROOT / CONFIG.get("realtime.live_models")
SCREEN = np.array([1680.0, 1050.0])
SHAPES = {"circular": "Circle", "rectangular": "Rect", "sinusoidal": "Sine"}


def live_models_ready():
    try:
        load_validation(LIVE_MODELS, CONFIG)
    except LiveModelError:
        return False
    return True


@pytest.mark.skipif(not (RAW_DIR / "data").exists(), reason="dataset not downloaded")
@pytest.mark.parametrize("speed", ["slow", "fast"])
@pytest.mark.parametrize("shape", SHAPES)
def test_own_target_moves_like_the_target_of_the_dataset(shape, speed):
    name = f"{SHAPES[shape]}_Groundtruth_{speed.capitalize()}.csv"
    path = next(RAW_DIR.rglob(name))
    recorded = pd.read_csv(path, header=None).to_numpy(float)[:6500, -2:]
    stimulus = create_stimulus(CONFIG, shape, speed)
    own = stimulus.position(np.arange(6500) * 0.004) * SCREEN
    assert np.median(np.linalg.norm(own - recorded, axis=1)) < 50  # 3% of the screen width
    extent = np.array([recorded.min(axis=0), recorded.max(axis=0)])
    np.testing.assert_allclose(stimulus.extent(26.0) * SCREEN, extent, atol=5)


@pytest.mark.skipif(not live_models_ready(), reason="live models not prepared")
@pytest.mark.parametrize("shape", SHAPES)
def test_steady_pursuit_with_irregular_frames_lies_within_the_training_range(shape):
    """Moving live samples to an even time grid once smoothed them and put them outside this range."""
    noise = 0.02
    stimulus = create_stimulus(CONFIG, shape, "slow")
    now = [0.0]
    feed = SimulatedFeed(lambda: now[0], noise=noise, blink_every_s=0)
    feed.look_at(lambda t: stimulus.position(max(0.0, t)))
    window = SampleWindow(8.0, 30.0, 0.8, 0.5)
    now[0] = 8.2
    to_screen = np.linalg.inv(feed.GAIN)
    for observation in feed.poll():
        s = observation.sample
        x, y = to_screen @ (np.array([s.x, s.y]) - feed.OFFSET) + 0.5
        window.add(
            GazeSample(s.frame_id, s.timestamp_s, x, y, CoordinateSpace.NORMALIZED, 1.0, True),
            tuple(stimulus.position(s.timestamp_s)),
        )
    gaze, target = window.read()
    segment = GazeSegment(gaze.timestamps_s, gaze.xy * SCREEN, CoordinateSpace.SCREEN_PX)
    models = {m.name: m for m in load_live_models(LIVE_MODELS, CONFIG, noise)}
    assert models["kosch"].estimator is None
    kalman = models["kalman"]
    features = extract_window_features(
        kalman.estimator, segment, target * SCREEN, stimulus.extent(26.0) * SCREEN, 8
    )
    assert kalman.covers(features)
