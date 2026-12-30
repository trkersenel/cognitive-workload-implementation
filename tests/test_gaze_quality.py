"""Speech check with a simulated face whose chin and lips move, whose eyes follow the target."""

from dataclasses import asdict, replace

import numpy as np
import pandas as pd
import pytest

from src.app import SessionRunner
from src.config import load_config
from src.contracts import GazeSample
from src.eye_tracking.feeds import Observation, SimulatedFeed
from src.eye_tracking.gaze_estimation import (
    EYE_BALL_CENTERS,
    EYE_CORNERS,
    EYE_RADIUS,
    FACE_LANDMARKS,
    FACE_MODEL,
    INNER_LIPS,
    MEDIAPIPE_FIELD_OF_VIEW,
    PUPIL_LANDMARKS,
    GazeModel,
    PoseFit,
    gazetimation_arrows,
    measure_face,
    repeat_gaze,
)
from src.main import main
from src.recording import SessionError, SessionWriter, read_session
from src.study.gaze_quality import (
    _calibration_points,
    evaluate_speech_check,
    find_mouth_movement,
    find_shift,
    format_speech_check,
    judge_shift,
    plan_speech_check,
    refit_calibration,
    subtract_silence,
    uncalibrated_gaze,
)
from tests.test_live import SCREEN, FakeClock, FakeDisplay

WIDTH, HEIGHT, DISTANCE = 1280, 720, 650.0
WORD_S = (0.5, 0.9)  # after the digit appeared


def look(screen_xy, chin_mm=0.0, lips_mm=0.0):
    """Return gaze point and face of an average head that looks at the screen and does not move.

    Args:
        screen_xy: Where the eyes look, as fractions of the screen.
        chin_mm: How far the chin is lowered.
        lips_mm: How far the lips are apart.
    """
    face = FACE_MODEL.copy()
    face[1, 1] -= chin_mm
    centers = np.array([center.ravel() for center in EYE_BALL_CENTERS])
    # In the face model, x grows to the person's right and y upwards. The camera is above the screen.
    x_mm = (screen_xy[0] - 0.5) * SCREEN.size_mm[0]
    y_mm = FACE_MODEL[2, 1] - 10 - screen_xy[1] * SCREEN.size_mm[1]
    sight = np.array([x_mm, y_mm, DISTANCE]) - centers
    irises = centers + EYE_RADIUS * sight / np.linalg.norm(sight, axis=1, keepdims=True)

    def project(points):
        x, y, depth = -points[:, 0], FACE_MODEL[2, 1] - points[:, 1], DISTANCE - points[:, 2]
        return np.column_stack([x, y]) / depth[:, None] * WIDTH + (WIDTH / 2, HEIGHT / 2)

    landmarks = np.zeros((478, 2))
    landmarks[list(FACE_LANDMARKS)] = project(face)
    landmarks[list(PUPIL_LANDMARKS)] = project(irises)
    for corners, center in zip(EYE_CORNERS, centers):
        landmarks[corners[1]] = 2 * project(center[None])[0] - landmarks[corners[0]]
    middle = FACE_MODEL[4:].mean(axis=0)
    landmarks[list(INNER_LIPS)] = project(middle + [[0, lips_mm / 2, 0], [0, -lips_mm / 2, 0]])

    matrix = np.eye(4)
    focal = HEIGHT / 2 / np.tan(np.radians(MEDIAPIPE_FIELD_OF_VIEW / 2))
    matrix[2, 3] = -DISTANCE / 10 * focal / WIDTH
    pupils, gaze = gazetimation_arrows(landmarks, WIDTH, HEIGHT, PoseFit.LEAST_SQUARES)
    arrow = (gaze - pupils).mean(axis=0)
    return gaze.mean(axis=0), measure_face(landmarks, matrix, WIDTH, HEIGHT, arrow)


class TalkingFace(SimulatedFeed):
    """Looks at the target. Chin and lips move for 0.4 s with each digit it has to say."""

    def __init__(
        self,
        clock,
        chin_mm=0.0,
        lips_mm=6.0,
        always_talks=False,
        blink_every=0,
        model=GazeModel.GAZETIMATION,
    ):
        super().__init__(clock, noise=0.0, blink_every_s=0, drop_share=0.0)
        self.model = model
        self.chin_mm, self.lips_mm = chin_mm, lips_mm
        self.always_talks, self.blink_every = always_talks, blink_every
        self.period, self.started = None, 0.0

    def _opening(self, time_s):
        """Return how far the mouth is open, from 0 to 1, and the number of the digit."""
        if self.period is None or time_s < self.started:
            return 0.0, 0
        number, since = divmod(time_s - self.started, self.period.digit_s)
        speaks = self.period.speaking or self.always_talks
        inside = speaks and WORD_S[0] <= since <= WORD_S[1]
        phase = (since - WORD_S[0]) / (WORD_S[1] - WORD_S[0])
        return (np.sin(np.pi * phase) ** 2 if inside else 0.0), int(number)

    def poll(self):
        observations = []
        for observation in super().poll():
            time_s = observation.sample.timestamp_s
            opening, digit = self._opening(time_s)
            gaze, face = look(self._target(time_s), self.chin_mm * opening, self.lips_mm * opening)
            if self.model in (GazeModel.ARROW, GazeModel.HEAD_COMPENSATED):
                gaze = np.array(repeat_gaze(face, self.model))
            openness = 1.0
            if self.blink_every and opening > 0.99 and digit % self.blink_every == 0:
                gaze, openness = gaze + (0, 60), 0.7  # eyelids that close halfway move the gaze point
            sample = GazeSample(
                observation.sample.frame_id,
                time_s,
                *gaze.tolist(),
                self.model.space,
                openness,
                True,
            )
            observations.append(Observation(sample, 0.0, face))
        return observations


class ToldRunner(SessionRunner):
    """Tells the simulated face what a person reads on the screen."""

    def _show_digits(self, period):
        self.feed.period, self.feed.started = period, self._clock() + period.lead_s
        return super()._show_digits(period)


@pytest.fixture(scope="module")
def record(tmp_path_factory):
    """Run a short speech check with a simulated face. The same face is only recorded once."""
    finished = {}

    def run(periods=4, digits=14, **face):
        key = (periods, digits, *sorted(face.items()))
        if key not in finished:
            folder, clock = tmp_path_factory.mktemp("speech"), FakeClock()
            model = face.get("model", GazeModel.GAZETIMATION)
            config = load_config().with_value("webcam.gaze_model", model.value)
            for name, value in {"periods": periods, "digits_per_period": digits}.items():
                config = config.with_value(f"study.speech_check.{name}", value)
            with SessionWriter(folder) as writer:
                runner = ToldRunner(
                    config,
                    TalkingFace(clock, **face),
                    FakeDisplay(clock),
                    writer,
                    SCREEN,
                    None,
                    folder / "calibration.json",
                    clock=clock,
                )
                runner.check_speech(plan_speech_check(config))
            finished[key] = read_session(writer.folder)
        return finished[key]

    return run


def shift_on_screen(session, chin_mm):
    """Return the true shift of gazetimation in millimetres, without using the speech check."""
    calibration, _ = refit_calibration(session, uncalibrated_gaze(session, GazeModel.GAZETIMATION))
    points = np.array([look((0.5, 0.5), chin)[0] for chin in (0.0, chin_mm)])
    still, moved = calibration.to_screen(points) * SCREEN.size_mm
    return np.linalg.norm(moved - still)


def by_model(check):
    return {shift.model: shift for shift in check.shifts}


# Plan


def test_plan_alternates_and_never_repeats_a_digit_at_once(config):
    periods = plan_speech_check(config)
    assert [p.label for p in periods[:4]] == ["silent-1", "speaking-1", "silent-2", "speaking-2"]
    assert [p.speaking for p in periods] == [False, True] * 3
    for period in periods:
        assert len(period.digits) == 16 and set(period.digits) == set(range(10))
        assert all(a != b for a, b in zip(period.digits, period.digits[1:]))
    assert plan_speech_check(config) == periods


def test_enough_digits_remain_if_blinks_hide_half_of_them(config):
    # In the first recording with a person, 16 of 28 spoken digits could be measured.
    spoken = sum(len(period.digits) for period in plan_speech_check(config) if period.speaking)
    assert spoken / 2 >= config.get("study.speech_check.min_digits")


# Complete checks


def test_shift_of_a_moving_chin_is_found_and_other_calculations_stay_still(record):
    session = record(chin_mm=5.0)
    check = evaluate_speech_check(session)
    assert check.objection == "" and (check.spoken, check.silent, check.n_digits) == (28, 0, 28)
    assert check.spoken_mm == pytest.approx(6, rel=0.1) and check.silent_mm < 0.1
    shifts = by_model(check)
    true_mm = shift_on_screen(session, 5.0)
    assert true_mm > check.limit_mm
    found = shifts["gazetimation"]
    assert found.shift_mm == pytest.approx(true_mm, rel=0.12)
    assert found.low_mm <= found.shift_mm <= found.high_mm and found.n_digits == 28
    assert found.vertical_mm > 10 * found.horizontal_mm
    assert found.result == "fails" and shifts["gazetimation_arrow"].result == "fails"
    # One of these holds chin and mouth still, the other does not use them.
    for model in ("gazetimation_fixed_mouth", "head_compensated"):
        assert shifts[model].shift_mm < 1 and shifts[model].result == "passes"


def test_lips_that_move_without_the_chin_cause_no_shift(record):
    check = evaluate_speech_check(record(chin_mm=0.0))
    assert check.objection == "" and check.spoken == 28
    for shift in check.shifts:
        assert shift.shift_mm < 1 and shift.result == "passes"


def test_blinks_while_speaking_are_not_taken_for_a_shift(record):
    shift = by_model(evaluate_speech_check(record(blink_every=5)))["gazetimation"]
    assert shift.shift_mm < 1 and shift.result == "passes"
    assert 20 <= shift.n_digits <= 28


def test_inaccurate_calibration_gives_no_verdict(record):
    session = record(chin_mm=5.0)
    config = session.info["config"]
    strict = {**config, "calibration": {**config["calibration"], "max_error_deg": 0.0}}
    check = evaluate_speech_check(replace(session, info={**session.info, "config": strict}))
    for shift in check.shifts:
        assert shift.result.startswith("calibration error") and shift.n_digits == 28


@pytest.mark.parametrize(
    ("face", "message"),
    [
        ({"lips_mm": 0.0}, "the mouth moved with only 0 of 28 spoken digits, 20 are needed"),
        ({"always_talks": True}, "the mouth also moved with 28 of 28 silent digits"),
    ],
)
def test_check_does_not_count_if_the_person_did_something_else(record, face, message):
    check = evaluate_speech_check(record(chin_mm=5.0, **face))
    assert check.objection == message
    text = format_speech_check(check)
    assert "SIMULATED GAZE" in text and "The check does not count" in text
    assert "passes" not in text and "fails" not in text


def test_stopped_check_and_other_sessions_are_refused(record, tmp_path):
    session = record()
    incomplete = {**session.info, "speech_check": session.info["speech_check"][:3]}
    with pytest.raises(SessionError, match="stopped before its end"):
        evaluate_speech_check(replace(session, info=incomplete))
    other = {key: value for key, value in session.info.items() if key != "speech_check"}
    with pytest.raises(SessionError, match="not a speech check"):
        evaluate_speech_check(replace(session, info=other))


def test_command_evaluates_a_recording_again(record, capsys):
    session = record(chin_mm=5.0)
    assert main(["speech-check", "--session", str(session.folder)]) == 0
    output = capsys.readouterr().out
    assert "gazetimation_arrow" in output and "28 of 28 spoken digits" in output
    assert (session.folder / "speech_check.json").is_file()


def test_eyes_have_time_to_arrive_before_the_first_digit(record):
    session = record(chin_mm=5.0)
    for period in session.info["speech_check"]:
        times = session.samples.loc[session.samples["trial_id"] == period["label"], "timestamp_s"]
        assert period["shown_s"][0] - times.iloc[0] == pytest.approx(2, abs=0.1)
        assert np.allclose(np.diff(period["shown_s"]), 2, atol=0.05)
        assert len(period["shown_s"]) == len(period["digits"]) == 14


# Recorded values


def test_recorded_face_points_give_the_same_gaze_again(record):
    """What is recorded has to be enough to try another calculation later."""
    session = record(chin_mm=5.0)
    rows = session.samples.iloc[::200]
    for row in rows.itertuples():
        landmarks = np.zeros((478, 2))
        points = [getattr(row, name) for name in session.samples.columns[-16:]]
        landmarks[list(FACE_LANDMARKS + PUPIL_LANDMARKS)] = np.reshape(points, (8, 2))
        _, gaze = gazetimation_arrows(landmarks, WIDTH, HEIGHT, PoseFit.LEAST_SQUARES)
        np.testing.assert_allclose(gaze.mean(axis=0), (row.camera_x, row.camera_y), atol=1e-6)


def test_gaze_of_every_calculation_is_available_whichever_was_used_live(record):
    session = record(chin_mm=5.0)
    recorded = uncalibrated_gaze(session, GazeModel.GAZETIMATION)
    settings = {**session.info["config"]["webcam"], "gaze_model": "head_compensated"}
    other = {**session.info, "config": {**session.info["config"], "webcam": settings}}
    computed = uncalibrated_gaze(replace(session, info=other), GazeModel.GAZETIMATION)
    np.testing.assert_allclose(computed, recorded, atol=1e-9)


@pytest.mark.parametrize("model", GazeModel)
def test_gaze_computed_again_from_a_recording_equals_the_one_used_live(record, model):
    session = record(periods=2, digits=3, chin_mm=5.0, model=model)
    gaze = uncalibrated_gaze(session, model)
    calibration, _ = refit_calibration(session, gaze)
    # Here the mouth is already held still in the gaze.
    used = session.info["calibration"]["mapping"]
    assert (used["mouth"] is not None) == (model is GazeModel.FIXED_MOUTH)
    assert calibration.to_dict() == {**used, "mouth": None}
    shown = session.samples["trial_id"].str.contains("silent|speaking").to_numpy()
    recorded = session.samples.loc[shown, ["gaze_x", "gaze_y"]].to_numpy()
    assert len(recorded) > 400
    np.testing.assert_allclose(calibration.to_screen(gaze[shown]), recorded, atol=1e-9)


def test_fixed_mouth_keeps_the_live_gaze_still_while_speaking(record):
    movement = {}
    for model in (GazeModel.GAZETIMATION, GazeModel.FIXED_MOUTH):
        samples = record(periods=2, digits=3, chin_mm=5.0, model=model).samples
        speaking = samples[samples["trial_id"] == "speaking-1"]
        movement[model] = np.ptp(speaking["gaze_y"]) * SCREEN.size_mm[1]
    assert movement[GazeModel.FIXED_MOUTH] < 1 < 18 < movement[GazeModel.GAZETIMATION]


def test_calibration_fitted_again_equals_the_one_used_live(record):
    session = record(chin_mm=5.0)
    gaze = uncalibrated_gaze(session, GazeModel.GAZETIMATION)
    calibration, quality = refit_calibration(session, gaze)
    assert calibration.to_dict() == session.info["calibration"]["mapping"]
    assert asdict(quality).items() <= session.info["calibration"].items()

    # The person repeated the calibration. The first attempt has to be ignored.
    points = ["calibration", "correction", "validation"]
    first = session.samples[session.samples["trial_id"].isin(points)]
    spoiled = first.assign(camera_x=first["camera_x"] * 3)
    twice = pd.concat([spoiled, session.samples], ignore_index=True)
    session = replace(session, samples=twice)
    again, _ = refit_calibration(session, uncalibrated_gaze(session, GazeModel.GAZETIMATION))
    assert again.to_dict() == calibration.to_dict()


def test_older_recordings_without_a_correction_are_evaluated_as_before(record):
    session = record(chin_mm=5.0)
    older = replace(session, samples=session.samples[session.samples["trial_id"] != "correction"])
    older = replace(older, samples=older.samples.reset_index(drop=True))
    calibration, quality = refit_calibration(older, uncalibrated_gaze(older, GazeModel.GAZETIMATION))
    assert calibration.degree and quality.accuracy_deg < 1


def test_only_the_last_visit_of_a_point_counts_even_if_nothing_came_between(record):
    """This happens if the point before a trial had to be shown again."""
    session = record(chin_mm=5.0)
    again = session.samples[session.samples["trial_id"] == "correction"]
    first = again.assign(timestamp_s=again["timestamp_s"] - 2.1, camera_x=0.0)
    twice = pd.concat([first, session.samples], ignore_index=True).sort_values("timestamp_s")
    twice = replace(session, samples=twice.reset_index(drop=True))
    expected = _calibration_points(
        session, uncalibrated_gaze(session, GazeModel.GAZETIMATION), "correction"
    )
    found = _calibration_points(twice, uncalibrated_gaze(twice, GazeModel.GAZETIMATION), "correction")
    assert len(found) == len(expected) == 1
    np.testing.assert_array_equal(found[0].camera_xy, expected[0].camera_xy)


# One digit


TIME = np.arange(60) / 30


def test_mouth_movement_has_the_right_size_and_time():
    opening = 5 * np.exp(-(((TIME - 0.8) / 0.1) ** 2))
    movement = find_mouth_movement(TIME, np.column_stack([opening, np.full(60, 50.0)]))
    assert movement.size_mm == pytest.approx(5, rel=0.1)
    assert movement.start_s == pytest.approx(0.68, abs=0.04)
    assert movement.end_s == pytest.approx(0.92, abs=0.04)
    rounded = find_mouth_movement(TIME, np.column_stack([np.zeros(60), 50 - opening]))
    assert asdict(rounded) == pytest.approx(asdict(movement))
    assert find_mouth_movement(TIME, np.full((60, 2), np.nan)) is None


def test_shift_ignores_drift_and_needs_enough_frames():
    drift = np.column_stack([20 * TIME, -10 * TIME])
    assert find_shift(TIME, drift, 0.6, 1.0) == pytest.approx([0, 0, 0], abs=1e-9)
    pushed = drift + np.where((TIME >= 0.6) & (TIME <= 1.0), 1.0, 0.0)[:, None] * (3, -4)
    assert find_shift(TIME, pushed, 0.6, 1.0) == pytest.approx([5, 4, 3])
    pushed[14:18] = np.nan  # closed eyes just before the word
    assert np.isnan(find_shift(TIME, pushed, 0.6, 1.0)).all()


def test_a_shift_is_found_again_in_noisy_gaze():
    """Noise alone would look like a shift of 27 mm. What silence shows has to be subtracted."""
    rng = np.random.default_rng(0)
    word = np.where((TIME >= 0.6) & (TIME <= 1.0), np.sin(np.pi * (TIME - 0.6) / 0.4), 0.0)

    def shifts(size_mm):
        pushed = size_mm * word[:, None] * (0.0, 1.0)
        gaze = [rng.normal(0, 18, (60, 2)) + pushed for _ in range(1000)]
        return np.array([find_shift(TIME, xy, 0.6, 1.0)[0] for xy in gaze])

    silent = shifts(0.0)
    assert np.sqrt((silent**2).mean()) == pytest.approx(27, abs=2)
    assert subtract_silence(shifts(0.0), silent) < 8
    assert subtract_silence(shifts(30.0), silent) == pytest.approx(30, rel=0.15)


@pytest.mark.parametrize(
    ("size", "low", "high", "result"),
    [
        (10, 4, 16, "passes"),
        (17, 12, 22, "passes"),
        (20, 14, 26, "fails"),
        (30, 19, 41, "fails"),
        (17, 0, 45, "unclear, the gaze is too noisy"),
        (30, 10, 45, "unclear, the gaze is too noisy"),
    ],
)
def test_wide_interval_is_neither_a_pass_nor_a_fail(size, low, high, result):
    assert judge_shift(size, low, high, limit=18, harmful=27) == result


def test_silence_is_subtracted_from_the_mean_square():
    assert subtract_silence(np.array([5.0, 5]), np.array([3.0, 3])) == pytest.approx(4)
    assert subtract_silence(np.array([1.0, 1]), np.array([3.0, 3])) == 0
