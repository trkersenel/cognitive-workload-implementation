"""Gaze check with a simulated face whose eyes follow the target and whose head may move."""

import json
from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from src.app import SessionRunner
from src.config import load_config
from src.contracts import GazeSample
from src.eye_tracking.feeds import Observation, SimulatedFeed
from src.eye_tracking.gaze_estimation import (
    FACE_LANDMARKS,
    PUPIL_LANDMARKS,
    GazeModel,
    PoseFit,
    gazetimation_arrows,
    repeat_gaze,
)
from src.main import main
from src.recording import (
    SessionError,
    SessionWriter,
    correction_label,
    read_session,
    replay,
)
from src.study.gaze_quality import (
    calibration_points,
    evaluate_gaze_check,
    format_gaze_check,
    measure_following,
    plan_gaze_check,
    refit_calibration,
    repeat_correction,
    uncalibrated_gaze,
)
from src.visualization.dashboard import TrialView, draw_trial, new_canvas
from tests.test_live import SCREEN, FakeClock, FakeDisplay
from tests.test_speech_check import HEIGHT, WIDTH, look

# With the space bar held, the calibration takes 28 s. Each trial follows 2 s after the one before.
CALIBRATED_S, TRIAL_S = 28.1, 12.0
STARTS_S = [30 + number * (TRIAL_S + 2) for number in range(3)]


class FollowingFace(SimulatedFeed):
    """Eyes that follow the target 0.1 s late.

    Args:
        vertical: Share of the target's vertical movement that they follow after the calibration.
        moves: Seconds after the start, and how far the head has moved from then on, as in ``look``.
    """

    def __init__(self, clock, vertical=1.0, moves=(), model=GazeModel.GAZETIMATION):
        super().__init__(clock, noise=0.0, blink_every_s=0, drop_share=0.0)
        self.start, self.vertical, self.moves, self.model = clock(), vertical, moves, model

    def poll(self):
        observations = []
        for observation in super().poll():
            time_s = observation.sample.timestamp_s
            since = time_s - self.start
            x, y = self._target(time_s - self.lag_s)
            if since > CALIBRATED_S:
                y = 0.5 + self.vertical * (y - 0.5)
            head_mm = (0.0, 0.0, 0.0)
            for begin, place in self.moves:
                head_mm = place if since >= begin else head_mm
            gaze, face = look((x, y), head_mm=head_mm)
            if self.model in (GazeModel.ARROW, GazeModel.HEAD_COMPENSATED):
                gaze = np.array(repeat_gaze(face, self.model))
            place = observation.sample.frame_id, time_s, *gaze.tolist()
            sample = GazeSample(*place, self.model.space, 1.0, True)
            observations.append(Observation(sample, 0.0, face))
        return observations


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    """Run a gaze check with a simulated face. The same face is only recorded once."""
    finished = {}

    def run(**face):
        key = tuple(sorted(face.items()))
        if key not in finished:
            folder, clock = tmp_path_factory.mktemp("gaze"), FakeClock()
            model = face.get("model", GazeModel.GAZETIMATION)
            config = load_config().with_value("webcam.gaze_model", model.value)
            config = config.with_value("stimulus.duration_s", TRIAL_S)
            config = config.with_value("realtime.show_feedback", False)
            with SessionWriter(folder) as writer:
                feed, display = FollowingFace(clock, **face), FakeDisplay(clock)
                path = folder / "calibration.json"
                runner = SessionRunner(config, feed, display, writer, SCREEN, None, path, clock=clock)
                runner.check_gaze(plan_gaze_check(config))
                writer.info["other_errors"] = runner.other_errors
                writer.info["shown_quality"] = runner._describe_quality()
            finished[key] = read_session(writer.folder)
        return finished[key]

    return run


def by_model(check, corrected=True):
    return {q.model: q for q in check.qualities if q.corrected == corrected}


def with_info(session, **changes):
    return replace(session, info={**session.info, **changes})


# Complete checks


def test_eyes_that_follow_the_target_reach_the_goal(record):
    session = record()
    assert session.trials["trajectory"].tolist() == ["circular", "rectangular", "sinusoidal"]
    assert session.trials["speed"].tolist() == ["slow"] * 3
    assert session.trials["n_back"].tolist() == [0, 0, 0]
    check = evaluate_gaze_check([session])
    assert (check.n_trials, check.n_days, check.usable_share) == (3, 1, 1.0)
    assert len(check.qualities) == 2 * len(GazeModel)
    for quality in check.qualities:
        assert quality.result == "reaches the goal"
        assert quality.error_deg < 0.5 and quality.later_deg < 0.5 and quality.distance_mm < 10
        assert quality.sideways == pytest.approx(1, abs=0.08)
        assert quality.vertical == pytest.approx(1, abs=0.08)


def test_share_of_the_vertical_movement_is_found_by_every_calculation(record):
    check = evaluate_gaze_check([record(vertical=0.5)])
    for quality in check.qualities:
        assert quality.vertical == pytest.approx(0.5, abs=0.05)
        assert quality.sideways == pytest.approx(1, abs=0.08)
        assert quality.vertical_by_trial == pytest.approx([0.5] * 3, abs=0.08)
        assert quality.result == "follows too little"


def test_correction_helps_after_a_small_head_movement(record):
    # 4.5 mm up between the calibration and the first trial. Within the limits, so nothing is left out.
    check = evaluate_gaze_check([record(moves=((CALIBRATED_S, (0.0, 4.5, 0.0)),))])
    assert check.usable_share == 1.0
    corrected, plain = by_model(check)["gazetimation"], by_model(check, False)["gazetimation"]
    assert plain.distance_mm > 18 > 10 > corrected.distance_mm
    assert plain.later_deg > 1.5 > 1.0 > corrected.later_deg
    assert plain.vertical == pytest.approx(corrected.vertical, abs=1e-6)
    assert plain.error_deg == pytest.approx(corrected.error_deg, abs=0.05)  # before the movement
    assert by_model(check, False)["head_compensated"].distance_mm < 10


def test_gaze_with_the_head_out_of_place_is_left_out(record):
    away = STARTS_S[0] + 6
    session = record(moves=((away, (0.0, 8.0, 0.0)), (away + 3, (0.0, 0.0, 0.0))))
    check = evaluate_gaze_check([session])
    assert check.usable_share == pytest.approx(1 - 3 / (3 * TRIAL_S), abs=0.01)
    still = evaluate_gaze_check([record()])
    for model, quality in by_model(check).items():
        assert quality.vertical == pytest.approx(by_model(still)[model].vertical, abs=0.03)


def test_nothing_is_claimed_if_the_head_was_away_after_the_trials(record):
    away = STARTS_S[2] + TRIAL_S - 0.5
    check = evaluate_gaze_check([record(moves=((away, (0.0, 8.0, 0.0)),))])
    for quality in check.qualities:
        assert np.isnan(quality.later_deg) and quality.result.startswith("not measured")


def test_verdict_needs_enough_trials_on_two_days(record):
    first, second = record(), record(vertical=0.5)
    later = with_info(second, session_id="2027-01-02_10-00-00")
    same_day = with_info(second, session_id=f"{first.info['session_id'][:10]}_00-00-00")
    assert not evaluate_gaze_check([first]).enough
    assert not evaluate_gaze_check([first, same_day]).enough
    check = evaluate_gaze_check([first, later])
    assert check.enough and (check.n_trials, check.n_days) == (6, 2)
    quality = by_model(check)["gazetimation"]
    assert quality.vertical == pytest.approx(0.75, abs=0.05) and len(quality.vertical_by_trial) == 6
    assert "no verdict yet" in format_gaze_check(evaluate_gaze_check([first]))
    assert "no verdict yet" not in format_gaze_check(check)
    with pytest.raises(SessionError, match="given twice"):
        evaluate_gaze_check([first, first])


def test_unfinished_checks_are_refused_and_nothing_is_replayed(record, tmp_path):
    session = record()
    unfinished = {key: value for key, value in session.info.items() if key != "gaze_check"}
    with pytest.raises(SessionError, match="not a finished gaze check"):
        evaluate_gaze_check([replace(session, info=unfinished)])
    assert session.predictions.empty
    with pytest.raises(SessionError, match="without workload models"):
        replay(session, tmp_path)


def test_command_evaluates_recordings_again(record, capsys):
    session = record(vertical=0.5)
    assert main(["gaze-quality", "--session", str(session.folder)]) == 0
    output = capsys.readouterr().out
    assert "SIMULATED GAZE" in output and "follows too little" in output
    assert all(model.value in output for model in GazeModel)
    saved = json.loads((session.folder / "gaze_quality.json").read_text())
    assert saved["n_trials"] == 3 and len(saved["qualities"]) == 8


def test_errors_of_all_calculations_are_shown_after_the_calibration(record):
    session = record()
    errors = session.info["other_errors"]
    assert set(errors) == {model.value for model in GazeModel} - {"gazetimation"}
    for name, error in errors.items():
        _, quality = refit_calibration(session, uncalibrated_gaze(session, GazeModel(name)))
        assert error == pytest.approx(quality.accuracy_deg, abs=1e-9)
    assert any("Other gaze calculations" in line for line in session.info["shown_quality"])


def test_panel_without_models_only_speaks_of_the_head():
    def draw(**values):
        canvas = new_canvas((1440, 900))
        head = {"show_feedback": False, "head_correction": "move left"}
        draw_trial(canvas, TrialView((0.1, 0.1), **head, **values))
        return canvas

    empty, without = new_canvas((1440, 900)), draw()
    workload = (without != draw(model="kalman", evidence="weak evidence")).any(axis=2)
    assert workload.sum() > 1000 and (without[workload] == empty[workload]).all()
    assert (without != empty).any()


# The share that the gaze follows


TIME = np.arange(0, 20, 1 / 30)
CIRCLE = 0.5 + 0.3 * np.column_stack([np.cos(0.7 * TIME), np.sin(0.7 * TIME)])


def test_followed_share_ignores_delay_shift_and_noise():
    rng = np.random.default_rng(0)
    late = 0.5 + 0.3 * np.column_stack([np.cos(0.7 * (TIME - 0.2)), np.sin(0.7 * (TIME - 0.2))])
    gaze = (late - 0.5) * (0.9, 0.3) + (0.6, 0.2) + rng.normal(0, 0.02, late.shape)
    assert measure_following(TIME, gaze, CIRCLE) == pytest.approx((0.9, 0.3), abs=0.01)
    gaze[rng.random(len(gaze)) < 0.3] = np.nan
    assert measure_following(TIME, gaze, CIRCLE) == pytest.approx((0.9, 0.3), abs=0.01)


def test_followed_share_is_zero_for_still_eyes_and_unknown_without_gaze():
    noise = np.random.default_rng(0).normal(0.5, 0.01, CIRCLE.shape)
    assert measure_following(TIME, noise, CIRCLE) == pytest.approx((0, 0), abs=0.01)
    assert np.isnan(measure_following(TIME, np.full(CIRCLE.shape, np.nan), CIRCLE)).all()


# Any gaze calculation, repeated on a recording


def test_recorded_face_points_give_the_same_gaze_again(record):
    """What is recorded has to be enough to try another calculation later."""
    session = record()
    for row in session.samples.iloc[::100].itertuples():
        landmarks = np.zeros((478, 2))
        points = [getattr(row, name) for name in session.samples.columns[-16:]]
        landmarks[list(FACE_LANDMARKS + PUPIL_LANDMARKS)] = np.reshape(points, (8, 2))
        _, gaze = gazetimation_arrows(landmarks, WIDTH, HEIGHT, PoseFit.LEAST_SQUARES)
        np.testing.assert_allclose(gaze.mean(axis=0), (row.camera_x, row.camera_y), atol=1e-6)


def test_gaze_of_every_calculation_is_available_whichever_was_used_live(record):
    session = record()
    recorded = uncalibrated_gaze(session, GazeModel.GAZETIMATION)
    settings = {**session.info["config"]["webcam"], "gaze_model": "head_compensated"}
    other = with_info(session, config={**session.info["config"], "webcam": settings})
    np.testing.assert_allclose(
        uncalibrated_gaze(other, GazeModel.GAZETIMATION), recorded, atol=1e-9
    )


@pytest.mark.parametrize("model", GazeModel)
def test_gaze_computed_again_from_a_recording_equals_the_one_used_live(record, model):
    places = [(1.0, 2.0, 0.0), (-2.0, 1.0, 4.0), (0.0, -2.0, 2.0)]
    moves = tuple(zip([start - 3 for start in STARTS_S], places))
    session = record(model=model, moves=moves)
    gaze = uncalibrated_gaze(session, model)
    calibration, quality = refit_calibration(session, gaze)
    used = session.info["calibration"]["mapping"]
    assert (used["mouth"] is not None) == (model is GazeModel.FIXED_MOUTH)
    # In the gaze computed again, the mouth is already held still.
    assert calibration.to_dict() == {**used, "mouth": None}
    assert asdict(quality).items() <= session.info["calibration"].items()
    for trial_id in session.trials["trial_id"]:
        calibration = repeat_correction(session, gaze, calibration, correction_label(trial_id))
        shown = session.samples["trial_id"] == trial_id
        recorded = session.samples.loc[shown, ["gaze_x", "gaze_y"]].to_numpy()
        assert len(recorded) == pytest.approx(30 * TRIAL_S, abs=3)
        np.testing.assert_allclose(calibration.to_screen(gaze[shown]), recorded, atol=1e-9)


def test_only_the_last_calibration_counts(record):
    session = record()
    calibration, _ = refit_calibration(session, uncalibrated_gaze(session, GazeModel.GAZETIMATION))
    points = ["calibration", "correction", "validation"]
    first = session.samples[session.samples["trial_id"].isin(points)]
    spoiled = first.assign(camera_x=first["camera_x"] * 3)
    twice = replace(session, samples=pd.concat([spoiled, session.samples], ignore_index=True))
    again, _ = refit_calibration(twice, uncalibrated_gaze(twice, GazeModel.GAZETIMATION))
    assert again.to_dict() == calibration.to_dict()


def test_older_recordings_without_a_correction_are_evaluated_as_before(record):
    # The head moves between the nine points and the one that corrects them.
    session = record(moves=((18.0, (0.0, 1.0, 0.0)),))
    gaze = uncalibrated_gaze(session, GazeModel.GAZETIMATION)
    expected, _ = refit_calibration(session, gaze, corrected=False)
    corrected, _ = refit_calibration(session, gaze)
    assert corrected.to_dict() != expected.to_dict()
    kept = session.samples["trial_id"] != "correction"
    older = replace(session, samples=session.samples[kept].reset_index(drop=True))
    found, _ = refit_calibration(older, gaze[kept])
    assert found.to_dict() == expected.to_dict()


def test_only_the_last_visit_of_a_point_counts_even_if_nothing_came_between(record):
    """This happens if the point before a trial had to be shown again."""
    session = record()
    again = session.samples[session.samples["trial_id"] == "correction-1"]
    first = again.assign(timestamp_s=again["timestamp_s"] - 2.1, camera_x=0.0)
    twice = pd.concat([first, session.samples], ignore_index=True).sort_values("timestamp_s")
    twice = replace(session, samples=twice.reset_index(drop=True))
    expected, found = (
        calibration_points(s, uncalibrated_gaze(s, GazeModel.GAZETIMATION), "correction-1")
        for s in (session, twice)
    )
    assert len(found) == len(expected) == 1
    np.testing.assert_array_equal(found[0].camera_xy, expected[0].camera_xy)
