"""Live models, monitor and complete sessions with simulated gaze and a simulated clock."""

import json
from dataclasses import replace

import numpy as np
import pytest

import src.app
import src.recording
from src.app import SessionCancelled, SessionRunner, TrialPlan
from src.contracts import CoordinateSpace, FaceMeasurement, GazeSample, TargetSpeed, WorkloadLevel
from src.data.preprocessing import resample, sliding_windows, smooth_gaze
from src.evaluation import live_models
from src.evaluation.live_models import (
    LiveModel,
    LiveModelError,
    Validation,
    build_features,
    choose_noise_level,
    fingerprint,
    live_config,
    load_live_models,
    validate,
)
from src.eye_tracking.feeds import SimulatedFeed
from src.eye_tracking.head_position import (
    HeadLimits,
    HeadPlace,
    average_place,
    find_head_correction,
    share_in_place,
)
from src.eye_tracking.webcam import CameraError
from src.models import ESTIMATORS, create_estimator
from src.performance import ResourceMeter, format_summary, summarize_rate, summarize_session
from src.realtime import Indicator, SampleWindow, WorkloadMonitor, majority_vote
from src.recording import (
    SessionError,
    SessionWriter,
    count_differences,
    read_session,
    to_trials,
)
from src.recording import replay as replay_session
from src.stimulus import create_stimulus
from src.visualization.dashboard import (
    IN_PLACE,
    KEY_SPACE,
    OUT_OF_PLACE,
    ScreenInfo,
    TrialView,
    draw_head_guide,
    draw_trial,
    new_canvas,
)

LOW, HIGH = WorkloadLevel.LOW, WorkloadLevel.HIGH
SCREEN = ScreenInfo((320, 200), (286.9, 179.3), True)


# Preparing the dataset


def test_resampling_keeps_the_path_at_30_hz(make_trials):
    trial = make_trials(1)[0]
    slower = resample(trial, 30)
    assert np.allclose(np.diff(slower.gaze.timestamps_s), 1 / 30)
    assert len(slower.gaze) == 180  # 6 s
    index = np.searchsorted(trial.gaze.timestamps_s, slower.gaze.timestamps_s[90] - 1e-9)
    np.testing.assert_allclose(slower.gaze.xy[90], trial.gaze.xy[index])


def test_sliding_windows_have_equal_length_and_overlap(make_trials):
    trial = resample(make_trials(1)[0], 30)
    windows = sliding_windows(trial, 4.0, 1.0)
    assert [len(w.gaze) for w in windows] == [120, 120, 120]
    starts = [w.gaze.timestamps_s[0] for w in windows]
    np.testing.assert_allclose(starts, [0, 1, 2], atol=1e-9)
    assert all(w.workload is trial.workload for w in windows)
    assert sliding_windows(trial, 7.0, 1.0) == []


def test_smoothing_uses_only_past_samples(circle_gaze):
    smooth = smooth_gaze(circle_gaze, 8)
    np.testing.assert_allclose(smooth.xy[20], circle_gaze.xy[13:21].mean(axis=0))
    np.testing.assert_allclose(smooth.xy[0], circle_gaze.xy[0])
    assert smooth_gaze(circle_gaze, 1) is circle_gaze


# Model preparation


@pytest.fixture(scope="module")
def short_config():
    from src.config import load_config

    config = load_config()
    for key, value in {
        "window_s": 3.0,
        "vote_length": 3,
        "noise_levels": [0.0, 0.02],
    }.items():
        config = config.with_value(f"realtime.{key}", value)
    return config


@pytest.fixture(scope="module")
def trained(short_config):
    """Models trained on synthetic trials. They test the software, not workload."""
    from tests.conftest import build_trials

    trials = [t for t in build_trials(4, n_samples=1500) if t.speed is TargetSpeed.SLOW]
    config = live_config(short_config)
    models = []
    for name in ESTIMATORS:
        features, labels, _ = build_features(name, 0.02, trials, config)
        estimator = create_estimator(name, config)
        estimator.fit_features(list(features), [WorkloadLevel(int(v)) for v in labels])
        wide = np.full(features.shape[-1], np.inf)
        scores = Validation(name, 0.02, 0.5, 0.4, 0.6, 0.8, 0.8)
        models.append(LiveModel(name, estimator, scores, "", -wide, wide))
    return models


def test_live_settings_do_not_change_the_offline_configuration(short_config):
    settings = {"kalman.normalization": "screen"}
    changed = live_config(short_config.with_value("realtime.model_settings", settings))
    assert changed.get("kalman.normalization") == "screen"
    assert short_config.get("kalman.normalization") == "minmax_from_target"


def test_validation_never_trains_on_the_held_out_participant(short_config, make_trials, monkeypatch):
    trials = [t for t in make_trials(4) if t.speed is TargetSpeed.SLOW]
    config = live_config(short_config)
    features, labels, people = build_features("kalman", 0.0, trials, config)
    tagged = np.column_stack([features, people])
    seen = []

    class Spy:
        def fit_features(self, rows, _):
            seen.append({row[-1] for row in rows})

        def predict_features(self, row):
            assert row[-1] not in seen[-1]
            return live_models.create_estimator.answer

    def create(*_):
        return Spy()

    from src.contracts import WorkloadEstimate

    create.answer = WorkloadEstimate(HIGH, 1.0)
    monkeypatch.setattr(live_models, "create_estimator", create)
    result = validate("kalman", 0.0, tagged, labels, people, config)
    assert len(seen) == 4 and all(len(group) == 3 for group in seen)
    assert (result.recall, result.specificity, result.mcc) == (1, 0, 0)
    assert not result.supported


@pytest.mark.parametrize(
    ("noise", "level"), [(0.0, 0.0), (0.012, 0.01), (0.049, 0.05), (0.054, 0.05), (0.06, None)]
)
def test_noise_level_is_the_closest_one_and_never_far_outside(noise, level):
    assert choose_noise_level(noise, [0.0, 0.01, 0.05]) == level
    assert choose_noise_level(float("nan"), [0.0]) is None


def test_stored_models_are_refused_when_missing_or_outdated(tmp_path, short_config):
    with pytest.raises(LiveModelError, match="train-live"):
        load_live_models(tmp_path, short_config, 0.01)
    content = {"fingerprint": "old", "validation": []}
    (tmp_path / "validation.json").write_text(json.dumps(content))
    with pytest.raises(LiveModelError, match="settings changed"):
        load_live_models(tmp_path, short_config, 0.01)


def test_unsupported_models_are_returned_with_a_reason(tmp_path, short_config):
    rows = [Validation("kosch", 0.02, 0.0, 0.0, 0.0, 1.0, 0.0).__dict__]
    content = {"fingerprint": fingerprint(short_config), "validation": rows}
    (tmp_path / "validation.json").write_text(json.dumps(content))
    models = {m.name: m for m in load_live_models(tmp_path, short_config, 0.02)}
    assert models["kosch"].estimator is None and "chance" in models["kosch"].reason
    assert "not validated" in models["kalman"].reason
    noisy = load_live_models(tmp_path, short_config, 0.5)
    assert all(m.estimator is None and "above the tested range" in m.reason for m in noisy)


def test_a_model_that_failed_with_less_noise_is_not_used(tmp_path, short_config):
    rows = [
        Validation("kalman", 0.0, 0.0, -0.1, 0.1, 0.5, 0.5).__dict__,
        Validation("kalman", 0.02, 0.2, 0.1, 0.3, 0.5, 0.7).__dict__,
    ]
    content = {"fingerprint": fingerprint(short_config), "validation": rows}
    (tmp_path / "validation.json").write_text(json.dumps(content))
    models = {m.name: m for m in load_live_models(tmp_path, short_config, 0.02)}
    assert models["kalman"].estimator is None and "luck" in models["kalman"].reason


# Window


def sample(time_s, x=0.5, y=0.5, valid=True, frame_id=0):
    if not valid:
        return GazeSample.lost(frame_id, time_s, CoordinateSpace.NORMALIZED)
    return GazeSample(frame_id, time_s, x, y, CoordinateSpace.NORMALIZED, 1.0, True)


def filled_window(lost=(), seconds=4.0, rate=30):
    window = SampleWindow(3.0, 30, min_valid_share=0.8, max_gap_s=0.5)
    for i in range(round(seconds * rate)):
        t = i / rate
        window.add(sample(t, x=t, valid=not any(a <= t < b for a, b in lost)), (t, 0.0))
    return window


def test_window_holds_the_latest_samples_with_their_own_times():
    gaze, target = filled_window().read()
    assert len(gaze) == 90
    assert gaze.timestamps_s[-1] == pytest.approx(119 / 30)
    np.testing.assert_allclose(gaze.xy[:, 0], gaze.timestamps_s)
    np.testing.assert_allclose(target[:, 0], gaze.timestamps_s)


def test_window_interpolates_a_blink_and_refuses_longer_losses():
    gaze, _ = filled_window(lost=[(2.0, 2.3)]).read()
    np.testing.assert_allclose(gaze.xy[:, 0], gaze.timestamps_s)
    assert filled_window(lost=[(2.0, 2.7)]).read() == "eyes lost for too long"
    assert filled_window(lost=[(3.4, 4.0)]).read() == "eyes lost for too long"
    many = [(1.1 + 0.6 * k, 1.5 + 0.6 * k) for k in range(5)]
    assert filled_window(lost=many).read() == "too many lost samples"
    assert filled_window(lost=[(0, 9)]).read() == "eyes lost for too long"


def test_window_needs_time_and_a_fast_enough_camera():
    assert filled_window(seconds=2.0).read() == "collecting data"
    assert filled_window(rate=15).read() == "too many lost samples"


def test_window_rejects_uncalibrated_or_unordered_samples():
    window = filled_window()
    with pytest.raises(ValueError, match="increasing"):
        window.add(sample(1.0), (0, 0))
    with pytest.raises(ValueError, match="Calibrate"):
        window.add(GazeSample(0, 9.0, 1, 1, CoordinateSpace.CAMERA_PX, 1.0, True), (0, 0))


# Monitor


def test_majority_vote():
    assert majority_vote([HIGH, LOW, HIGH]) is HIGH
    assert majority_vote([LOW]) is LOW
    assert majority_vote([HIGH, LOW]) is None
    assert majority_vote([]) is None


def run_monitor(models, config, speed="slow", spread=0.0, target_visible=True, seconds=8.0):
    stimulus = create_stimulus(config, "circular", speed)
    monitor = WorkloadMonitor(models, config)
    monitor.start_trial(stimulus.extent(26.0), stimulus.speed_name)
    rng = np.random.default_rng(0)
    states = []
    for i in range(round(seconds * 30)):
        t = i / 30
        x, y = stimulus.position(t)
        dx, dy = rng.normal(0, 0.02, 2) + spread * np.sin(2 * np.pi * 0.7 * t + np.array([0, 1]))
        target = (x, y) if target_visible else (np.nan, np.nan)
        states.append(monitor.update(sample(t, x + dx, y + dy), target))
    return states


def test_all_four_models_decide_once_per_second(trained, short_config):
    states = run_monitor(trained, short_config)
    decisions = [d for s in states for d in s.decisions]
    times = sorted({d.timestamp_s for d in decisions})
    assert np.allclose(np.diff(times), 1.0, atol=0.04) and len(times) == 6
    assert {d.model for d in decisions} == set(ESTIMATORS)
    assert all(d.level is not None and np.isfinite(d.score) for d in decisions)
    assert states[0].indicator is Indicator.UNCERTAIN and states[0].reason == "collecting data"


def test_live_window_and_training_window_give_the_same_features(trained, short_config, monkeypatch):
    """The live path must not alter the gaze in a way the training data was not altered."""
    captured = {}
    original = live_models.extract_window_features

    def spy(estimator, gaze, target, scale, frames):
        features = original(estimator, gaze, target, scale, frames)
        captured.setdefault(estimator.name, features)
        return features

    monkeypatch.setattr("src.realtime.extract_window_features", spy)
    config = live_config(short_config)
    run_monitor(trained, short_config)

    stimulus = create_stimulus(config, "circular", "slow")
    times = np.arange(90) / 30
    rng = np.random.default_rng(0)
    screen = np.array(config.get("dataset.screen_size_px"))
    from src.contracts import GazeSegment

    noise = np.array([rng.normal(0, 0.02, 2) for _ in times])
    target = stimulus.position(times) * screen
    gaze = GazeSegment(times, target + noise * screen, CoordinateSpace.SCREEN_PX)
    for model in trained:
        expected = original(model.estimator, gaze, target, stimulus.extent(26.0) * screen, 8)
        np.testing.assert_allclose(captured[model.name], expected, rtol=1e-6, atol=1e-9)


def test_kosch_needs_the_target_and_the_others_do_not(trained, short_config):
    states = run_monitor(trained, short_config, target_visible=False)
    levels = {d.model: d for s in states for d in s.decisions}
    assert levels["kosch"].level is None and "target" in levels["kosch"].reason
    assert all(levels[name].level is not None for name in ("kalman", "bspline", "bspline_adaptive"))


@pytest.mark.parametrize("speed", ["fast", 300])
def test_models_refuse_speeds_they_were_not_trained_on(trained, short_config, speed):
    states = run_monitor(trained, short_config, speed=speed)
    assert {d.level for s in states for d in s.decisions} == {None}
    assert states[-1].indicator is Indicator.UNCERTAIN and "slow" in states[-1].reason


def test_gaze_outside_the_training_range_gets_no_answer(trained, short_config):
    narrow = [
        replace(m, feature_low=np.zeros(3), feature_high=np.zeros(3)) if m.name == "kalman" else m
        for m in trained
    ]
    states = run_monitor(narrow, short_config)
    assert states[-1].indicator is Indicator.UNCERTAIN and "unlike" in states[-1].reason


def test_long_loss_turns_the_indicator_gray(trained, short_config):
    monitor = WorkloadMonitor(trained, short_config)
    stimulus = create_stimulus(short_config, "circular", "slow")
    monitor.start_trial(stimulus.extent(26.0), "slow")
    states = [
        monitor.update(sample(i / 30, *stimulus.position(i / 30), valid=i < 150), (0.5, 0.5))
        for i in range(210)
    ]
    assert states[149].indicator is not Indicator.UNCERTAIN
    assert states[-1].indicator is Indicator.UNCERTAIN and "lost" in states[-1].reason


# Complete sessions


class FakeDisplay:
    """Advances the clock by one image at 60 Hz and always holds the space bar."""

    size_px = SCREEN.size_px

    def __init__(self, clock, quit_after=None):
        self.clock = clock
        self.shown = 0
        self.quit_after = quit_after

    def show(self, canvas):
        assert canvas.shape == (200, 320, 3)
        self.clock.now += 1 / 60
        self.shown += 1
        return 27 if self.quit_after and self.shown > self.quit_after else KEY_SPACE

    def close(self):
        pass


class FakeClock:
    now = 50.0

    def __call__(self):
        return self.now


@pytest.fixture
def run_session(tmp_path, short_config, trained, monkeypatch):
    def fake_loader(folder, config, sample_noise, objection=""):
        if objection:
            return [LiveModel(m.name, None, None, objection) for m in trained]
        return trained

    for module in (src.app, src.recording):
        monkeypatch.setattr(module, "load_live_models", fake_loader)

    def run(plans, feed_options=None, feed=None, quit_after=None, reuse=False, name="rec", clock=None):
        clock = clock or FakeClock()
        source = feed or SimulatedFeed(clock, **(feed_options or {}))
        with SessionWriter(tmp_path / name) as writer:
            SessionRunner(
                short_config,
                source,
                FakeDisplay(clock, quit_after),
                writer,
                SCREEN,
                tmp_path,
                tmp_path / "calibration.json",
                reuse,
                clock,
            ).run(plans)
        return read_session(writer.folder)

    return run


def plan(config, shape="circular", duration=8.0, n_back=None):
    return TrialPlan(create_stimulus(config, shape, "slow"), duration, n_back)


def test_session_records_everything_and_can_be_replayed(run_session, short_config, tmp_path):
    plans = [plan(short_config), plan(short_config, "rectangular", n_back=2)]
    session = run_session(plans)
    assert session.info["simulated"] is True and session.info["source"] == "simulated"
    assert session.info["config_sha256"] == short_config.sha256()
    assert session.info["calibration"]["accuracy"] < 0.03
    assert session.info["calibration"]["sample_noise"] == pytest.approx(0.02, rel=0.2)
    assert list(session.trials["trajectory"]) == ["circular", "rectangular"]
    np.testing.assert_allclose(session.trials["end_s"] - session.trials["start_s"], 8, atol=0.05)
    points = {"calibration", "correction", "validation", "correction-1", "correction-2"}
    assert set(session.samples["trial_id"]) == points | {"1", "2"}
    assert set(session.predictions["model"]) == set(ESTIMATORS)

    decisions = replay_session(session, tmp_path)
    assert len(decisions) == len(session.predictions) > 0
    assert count_differences(session.predictions, decisions) == 0
    decisions.loc[0, "score"] += 0.1
    assert count_differences(session.predictions, decisions) == 1


def test_target_in_the_recording_belongs_to_the_time_of_the_sample(run_session, short_config):
    session = run_session([plan(short_config)])
    rows = session.samples[session.samples["trial_id"] == "1"]
    start = session.trials["start_s"][0]
    expected = create_stimulus(short_config, "circular", "slow").position(
        rows["timestamp_s"].to_numpy() - start
    )
    recorded = rows[["target_x", "target_y"]].to_numpy()
    assert np.isfinite(recorded).all()
    np.testing.assert_allclose(recorded, expected, atol=2e-4)


def test_only_stated_labels_become_training_trials(run_session, short_config):
    session = run_session([plan(short_config), plan(short_config, n_back=0)])
    trials = to_trials(session, participant_id=5)
    assert len(trials) == 1
    assert trials[0].n_back == 0 and trials[0].participant_id == 5
    assert trials[0].gaze.space is CoordinateSpace.SCREEN_PX
    distance = np.linalg.norm(trials[0].gaze.xy - trials[0].target_xy, axis=1)
    assert np.nanmedian(distance) < 200


def test_performance_figures_match_the_simulation(run_session, short_config):
    session = run_session([plan(short_config)], {"drop_share": 0.05, "blink_every_s": 0})
    summary = summarize_session(session)
    trial = summary["trials"][0]
    assert trial["camera"]["average_hz"] == pytest.approx(28.5, abs=1.2)
    assert 0.01 < trial["camera"]["dropped_share"] < 0.12
    assert trial["display"]["average_hz"] == pytest.approx(60, abs=0.5)
    assert trial["tracking_available"] == 1.0
    assert trial["gaze_lag_s"] == pytest.approx(0.1, abs=0.03)
    text = format_summary(summary)
    assert "NOT measured" in text and "camera" in text


def test_calibration_can_be_reused(run_session, short_config):
    first = run_session([plan(short_config, duration=4)])
    second = run_session([plan(short_config, duration=4)], reuse=True, name="again")
    assert "calibration" not in set(second.samples["trial_id"])
    assert second.info["calibration"]["mapping"] == first.info["calibration"]["mapping"]


def test_session_survives_quitting_and_camera_loss_with_files_closed(
    run_session, short_config, tmp_path
):
    with pytest.raises(SessionCancelled):
        run_session([plan(short_config)], quit_after=1800, name="quit")
    folder = next((tmp_path / "quit").iterdir())
    assert read_session(folder).info["resources"]["peak_memory_mb"] > 0

    class BrokenFeed(SimulatedFeed):
        def poll(self):
            raise CameraError("unplugged")

    with pytest.raises(CameraError):
        run_session([plan(short_config)], feed=BrokenFeed(lambda: 0.0), name="broken")
    assert (next((tmp_path / "broken").iterdir()) / "session.json").is_file()


def test_poor_calibration_blocks_all_estimates(run_session, short_config, tmp_path):
    """The gaze moves with something else than the target, as it did in the first real recording."""

    class Wandering(SimulatedFeed):
        def _sample(self, time_s):
            s = super()._sample(time_s)
            return replace(s, x=s.x + 50 * np.sin(1.3 * time_s), y=s.y + 30 * np.cos(0.7 * time_s))

    clock = FakeClock()
    session = run_session([plan(short_config)], feed=Wandering(clock), clock=clock)
    assert session.info["calibration"]["accuracy_deg"] > 3
    assert "limit is 3.0" in session.info["calibration"]["objection"]
    assert len(session.predictions) > 0 and session.predictions["level"].isna().all()
    assert set(session.predictions["indicator"]) == {"uncertain"}
    assert session.predictions["reason"].str.contains("calibration error").all()
    assert count_differences(session.predictions, replay_session(session, tmp_path)) == 0


# Correction before each trial. A calibration takes 28 s, and the point before a trial 2 s. In these tests
# the space bar is always held, so that everything follows at once.


class SlippingGaze(SimulatedFeed):
    """Gaze that is shifted, as after a small head movement, or lost from some time on.

    ``changes`` holds seconds after the start and the shift from then on in screen fractions, or None.
    """

    def __init__(self, clock, changes):
        super().__init__(clock, blink_every_s=0, drop_share=0)
        self.start, self.changes = clock(), changes

    def _sample(self, time_s):
        s = super()._sample(time_s)
        shift = (0.0, 0.0)
        for begin, change in self.changes:
            shift = change if time_s - self.start >= begin else shift
        if shift is None:
            return GazeSample.lost(s.frame_id, time_s, s.space)
        x, y = self.GAIN @ shift
        return replace(s, x=s.x + x, y=s.y + y)


def test_gaze_is_corrected_before_each_trial(run_session, short_config, tmp_path):
    clock = FakeClock()
    feed = SlippingGaze(clock, [(28.1, (0.05, -0.2)), (36.1, (-0.1, 0.15))])
    plans = [plan(short_config, duration=6)] * 2
    session = run_session(plans, feed=feed, clock=clock)
    corrections = session.info["corrections"]
    assert corrections["1"]["shift"] == pytest.approx([-0.05, 0.2], abs=0.02)
    assert corrections["2"]["shift"] == pytest.approx([0.1, -0.15], abs=0.02)
    for trial in summarize_session(session)["trials"]:
        assert trial["median_distance_to_target_mm"] < 20  # each shift alone moves it by 30 mm or more
    assert len(session.predictions) > 0
    assert count_differences(session.predictions, replay_session(session, tmp_path)) == 0


def test_correction_is_repeated_if_the_eyes_were_not_seen(run_session, short_config, caplog):
    clock = FakeClock()
    feed = SlippingGaze(clock, [(28.1, None), (30.1, (0.0, 0.1))])
    session = run_session([plan(short_config, duration=4)], feed=feed, clock=clock)
    assert "not seen long enough" in caplog.text
    assert session.info["corrections"]["1"]["shift"] == pytest.approx([0, -0.1], abs=0.02)
    rows = session.samples[session.samples["trial_id"] == "correction-1"]
    assert len(rows) == pytest.approx(2 * 36, abs=4)


def test_head_position_at_the_correction_counts_during_the_trial(
    run_session, short_config, tmp_path
):
    limit = short_config.get("calibration.head_limits.shift_mm")
    clock = FakeClock()
    # Within the limit both times, but not compared with the calibration.
    moves = [(28.1, 34, {"head_y": 0.8 * limit}), (34, 99, {"head_y": 1.6 * limit})]
    session = run_session(
        [plan(short_config, duration=8)], feed=MovingHead(clock, moves), clock=clock
    )
    assert session.info["corrections"]["1"]["head"]["y"] == pytest.approx(0.8 * limit)
    assert summarize_session(session)["trials"][0]["head_in_place"] == 1.0
    assert not session.predictions["reason"].str.contains("head moved", na=False).any()
    assert count_differences(session.predictions, replay_session(session, tmp_path)) == 0


def test_head_pose_is_recorded_and_older_recordings_stay_readable(tmp_path):
    face = FaceMeasurement(*np.arange(10.0))
    with SessionWriter(tmp_path) as writer:
        writer.write_sample("1", sample(1.0), sample(1.0), (0.5, 0.5), 0.01, 0.02, face)
        writer.write_sample("1", sample(2.0), sample(2.0), (0.5, 0.5), 0.01, 0.02)
    rows = read_session(writer.folder).samples
    assert rows.loc[0, "head_yaw":"arrow_y"].tolist() == list(range(10))
    assert rows.loc[1, "head_yaw":"arrow_y"].isna().all()

    before_head_pose = rows.loc[:, :"output_latency_ms"]
    before_face_points = rows.loc[:, :"arrow_y"]
    for old, known in ((before_head_pose, False), (before_face_points, True)):
        old.to_csv(writer.folder / "samples.csv", index=False)
        again = read_session(writer.folder).samples
        assert list(again.columns) == list(rows.columns)
        assert again["head_yaw"].notna()[0] == known and again["camera_x"].notna().all()
        assert again["mouth_open"].isna().all() and again["left_pupil_y"].isna().all()
    rows.loc[:, :"head_z"].to_csv(writer.folder / "samples.csv", index=False)
    with pytest.raises(SessionError, match="unexpected columns"):
        read_session(writer.folder)


def test_mouth_and_face_points_are_recorded(tmp_path):
    face = FaceMeasurement(*np.arange(11.0), tuple(np.arange(100.0, 116.0)))
    with SessionWriter(tmp_path) as writer:
        writer.write_sample("1", sample(1.0), sample(1.0), (0.5, 0.5), 0.01, 0.02, face)
    session = read_session(writer.folder)
    row = next(session.samples.itertuples())
    assert row.mouth_open == 10 and (row.nose_x, row.nose_y, row.left_pupil_y) == (100, 101, 115)
    assert src.recording.read_face(row) == face


def test_recordings_from_before_the_study_can_still_be_used(run_session, short_config, tmp_path):
    """Their configuration has no section for it."""
    session = run_session([plan(short_config)])
    values = {key: value for key, value in session.info["config"].items() if key != "study"}
    old = replace(session, info={**session.info, "config": values})
    assert len(session.predictions) > 0
    assert count_differences(session.predictions, replay_session(old, tmp_path)) == 0


# Head position

PLACE, LIMITS = HeadPlace(5, -5, 600, 1, 8), HeadLimits(10, 30, 5)


def face_at(x=5.0, y=-5.0, z=600.0, yaw=1.0, pitch=8.0):
    return FaceMeasurement(yaw, pitch, 0, x, y, z, 0, 0, 0, 0)


@pytest.mark.parametrize(
    ("moved", "correction"),
    [
        ({}, ""),
        ({"x": 14, "y": -14, "z": 629, "yaw": 5.9, "pitch": 3.1}, ""),
        ({"x": 16}, "move right"),  # right in the image is the person's left
        ({"x": -6}, "move left"),
        ({"y": 6}, "move up"),
        ({"y": -16}, "move down"),
        ({"z": 631}, "move closer"),
        ({"z": 569}, "move back"),
        ({"yaw": -4.1}, "turn your head back"),
        ({"pitch": 13.1}, "turn your head back"),
        ({"x": 16, "z": 700}, "move closer"),  # the larger mistake first
    ],
)
def test_head_correction_names_the_way_back(moved, correction):
    assert find_head_correction(face_at(**moved), PLACE, LIMITS) == correction


def test_start_position_accepts_any_rotation():
    assert find_head_correction(face_at(yaw=60), HeadPlace(5, -5, 600), LIMITS) == ""


def test_average_place_ignores_a_short_movement():
    faces = [face_at()] * 9 + [face_at(x=80)]
    assert average_place(faces) == PLACE
    assert share_in_place(faces, PLACE, LIMITS) == 0.9
    assert np.isnan(share_in_place([], PLACE, LIMITS))


def test_window_drops_gaze_recorded_with_the_head_out_of_place():
    window = SampleWindow(3.0, 30, min_valid_share=0.8, max_gap_s=0.5)
    answers = {}
    for i in range(240):
        t = i / 30
        window.add(sample(t, x=9.0 if 2 <= t < 2.3 else t), (t, 0.0), not 2 <= t < 2.3)
        if i == 110:
            gaze, _ = window.read()
            np.testing.assert_allclose(gaze.xy[:, 0], gaze.timestamps_s)  # 9.0 is not in it
    window = SampleWindow(3.0, 30, min_valid_share=0.8, max_gap_s=0.5)
    for i in range(240):
        t = i / 30
        window.add(sample(t), (t, 0.0), not 3 <= t < 3.8)
        answers[i] = window.read()
    assert not isinstance(answers[100], str)
    assert answers[114] == answers[160] == "head moved, collecting new data"
    assert not isinstance(answers[239], str)  # usable again once the movement has left the window


class MovingHead(SimulatedFeed):
    """Moves the head during a part of the session, given in seconds after the start."""

    def __init__(self, clock, moves, **options):
        super().__init__(clock, **options)
        self.start, self.moves = clock(), moves

    def poll(self):
        def face(time_s):
            for begin, end, change in self.moves:
                if begin <= time_s - self.start < end:
                    return None if change is None else replace(self.FACE, **change)
            return self.FACE

        return [replace(o, face=face(o.sample.timestamp_s)) for o in super().poll()]


def test_moved_head_turns_the_indicator_gray_and_shows_the_way_back(
    run_session, short_config, tmp_path, monkeypatch
):
    views = []
    monkeypatch.setattr(src.app, "draw_trial", lambda _, view: views.append(replace(view)))
    clock = FakeClock()
    # The trial starts 30 s after the session, see above.
    feed = MovingHead(clock, [(37, 39, {"head_x": 25})], blink_every_s=0)
    session = run_session([plan(short_config, duration=16)], feed=feed, clock=clock)
    trial_start = session.trials["start_s"][0] - 50
    shown = {round(trial_start + i / 60, 1): view for i, view in enumerate(views)}
    assert shown[36.8].head_correction == "" and shown[36.8].indicator is not Indicator.UNCERTAIN
    assert shown[38.5].head_correction == "move right"
    assert shown[38.5].indicator is Indicator.UNCERTAIN
    assert shown[39.5].head_correction == ""
    assert shown[45.0].indicator is not Indicator.UNCERTAIN
    reasons = session.predictions["reason"].dropna()
    assert reasons.str.contains("head moved").any()

    assert session.info["calibration"]["head"]["z"] == 650
    assert count_differences(session.predictions, replay_session(session, tmp_path)) == 0
    in_place = summarize_session(session)["trials"][0]["head_in_place"]
    assert in_place == pytest.approx(14 / 16, abs=0.02)
    assert "head in place" in format_summary(summarize_session(session))


def test_trial_may_start_farther_away_than_the_head_may_move_during_it(run_session, short_config):
    wide = short_config.get("calibration.head_return_limits.shift_mm")
    narrow = short_config.get("calibration.head_limits.shift_mm")
    assert narrow < 0.9 * wide
    clock, start = FakeClock(), 0.9 * wide
    moves = [(28.1, 34, {"head_y": start}), (34, 99, {"head_y": start + 1.2 * narrow})]
    feed = MovingHead(clock, moves, blink_every_s=0, drop_share=0)
    session = run_session([plan(short_config, duration=8)], feed=feed, clock=clock)
    until_moved = (34 - (session.trials["start_s"][0] - 50)) / 8
    in_place = summarize_session(session)["trials"][0]["head_in_place"]
    assert in_place == pytest.approx(until_moved, abs=0.01) and 0.4 < in_place < 0.6


def test_calibration_starts_only_with_the_head_in_the_outline(run_session, short_config):
    clock = FakeClock()
    feed = MovingHead(clock, [(0, 4, {"head_z": 900}), (4, 6, None)])
    session = run_session([plan(short_config, duration=4)], feed=feed, clock=clock)
    first = session.samples["timestamp_s"].min() - 50
    assert 6 + short_config.get("calibration.settle_s") <= first < 7.2


def test_calibration_is_repeated_after_a_head_movement(run_session, short_config):
    clock = FakeClock()
    feed = MovingHead(clock, [(10, 20, {"head_y": 30})])
    session = run_session([plan(short_config, duration=4)], feed=feed, clock=clock)
    rows = (session.samples["trial_id"] == "calibration").sum()
    assert rows > 1.8 * 9 * 1.2 * 30
    assert session.info["calibration"]["head"]["y"] == 0


def test_reused_calibration_needs_the_same_head_position(run_session, short_config):
    run_session([plan(short_config, duration=4)])
    clock = FakeClock()
    feed = MovingHead(clock, [(0, 5, {"head_x": 25})])
    session = run_session(
        [plan(short_config, duration=4)], feed=feed, clock=clock, reuse=True, name="again"
    )
    assert session.trials["start_s"][0] - 50 >= 5


def count_pixels(image, color):
    return int((np.abs(image.astype(int) - color).max(axis=2) < 12).sum())


def test_outline_is_dashed_mirrored_and_changes_its_color():
    size = (1440, 900)

    def draw(head, correction):
        canvas = new_canvas(size)
        place = HeadPlace(0, 0, 650)
        draw_head_guide(canvas, ["line"], None, place, head, correction)
        return canvas

    empty, wrong = draw(None, "no face found"), draw(HeadPlace(100, 0, 650), "move right")
    right = draw(HeadPlace(0, 0, 650), "")
    assert count_pixels(empty, OUT_OF_PLACE) > 500 and count_pixels(empty, IN_PLACE) == 0
    assert count_pixels(right, IN_PLACE) > 500 and count_pixels(right, OUT_OF_PLACE) == 0
    # The person is too far to their left, which is left in a mirror.
    extra = np.argwhere(np.abs(wrong[:500].astype(int) - empty[:500]).max(axis=2) > 60)
    assert extra[:, 1].mean() < 700


def test_warning_is_shown_even_without_feedback():
    view = TrialView((0.1, 0.1), show_feedback=False, head_place=PLACE, head=PLACE)
    quiet, warned = new_canvas((1440, 900)), new_canvas((1440, 900))
    draw_trial(quiet, view)
    draw_trial(warned, replace(view, head_correction="move back"))
    assert count_pixels(quiet, OUT_OF_PLACE) == 0 < count_pixels(warned, OUT_OF_PLACE)


def test_frozen_camera_turns_the_indicator_gray(run_session, short_config, monkeypatch):
    """Without samples the monitor is not called, so it would keep showing its last answer."""
    views = []
    monkeypatch.setattr(
        src.app, "draw_trial", lambda _, view: views.append((view.indicator, view.reason, view.fps))
    )

    class Freezing(SimulatedFeed):
        def poll(self):
            observations = super().poll()
            return [] if len(views) > 360 else observations  # after 6 of 9 s

    clock = FakeClock()
    run_session([plan(short_config, duration=9)], feed=Freezing(clock), clock=clock)
    assert views[355][0] is not Indicator.UNCERTAIN
    assert views[-1] == (Indicator.UNCERTAIN, "no images from the camera", 0.0)


def test_finished_parts_are_on_disk_before_the_session_ends(tmp_path):
    with SessionWriter(tmp_path) as writer:
        writer.write("stimulus", "1", 0.0, 0.5, 0.5)
        writer.save()
        assert "0.5" in (writer.folder / "stimulus.csv").read_text()
        assert (writer.folder / "session.json").is_file()


def test_no_video_is_recorded_by_default(config, run_session, short_config):
    assert config.get("webcam.record_video") is False
    session = run_session([plan(short_config, duration=4)])
    assert {p.suffix for p in session.folder.iterdir()} == {".csv", ".json"}


def test_damaged_sessions_are_reported(tmp_path):
    with pytest.raises(SessionError, match="missing"):
        read_session(tmp_path)
    (tmp_path / "session.json").write_text("{")
    with pytest.raises(SessionError, match="damaged"):
        read_session(tmp_path)
    with SessionWriter(tmp_path / "x") as writer, pytest.raises(ValueError, match="needs"):
        writer.write("stimulus", 1)


def test_rate_summary_counts_missing_frames():
    times = np.delete(np.arange(100) / 30, [10, 50, 51])
    summary = summarize_rate(times)
    assert summary.dropped == 3 and summary.dropped_share == pytest.approx(0.03)
    with pytest.raises(ValueError, match="three"):
        summarize_rate([0, 1])


def test_a_late_frame_is_not_a_dropped_frame():
    times = np.arange(100) / 30
    times[40] += 0.6 / 30
    assert summarize_rate(times).dropped == 0


def test_resource_meter_reports_plausible_values():
    values = ResourceMeter().read()
    assert 20 < values["peak_memory_mb"] < 8000
    assert values["cpu_percent_of_one_core"] >= 0
