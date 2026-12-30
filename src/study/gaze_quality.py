"""Gaze check: how well does each gaze calculation work while a person has nothing else to do?

A recording holds everything the gaze calculations need. Each of them can therefore be repeated and
calibrated afterwards, as if it had been used live. The speech check does this, too.

In the gaze check, a person follows the target without any other task. Right after the last trial, the
points that measure the error of a calibration are shown once more. For each calculation this gives

* its error after the calibration and after the trials,
* the share of the target's movement that the gaze follows, sideways and vertically,
* the distance between gaze and target.

As in the application, gaze with the head out of place is left out. The paper mentions no correction before
a trial, so everything is measured with and without it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.app import TrialPlan
from src.config import Config
from src.contracts import FaceMeasurement, FloatArray
from src.eye_tracking.calibration import (
    CalibrationError,
    CalibrationPoint,
    CalibrationQuality,
    ScreenCalibration,
    correct_shift,
    fit_calibration,
    measure_quality,
)
from src.eye_tracking.gaze_estimation import GazeModel, RestingMouth, repeat_gaze
from src.eye_tracking.head_position import find_head_correction
from src.recording import (
    AFTERWARDS,
    CALIBRATION,
    CORRECTION,
    VALIDATION,
    Session,
    SessionError,
    correction_label,
    read_face,
    read_head_rule,
    session_config,
)
from src.stimulus import create_stimulus
from src.synchronization import estimate_lag

MIN_FRAMES = 30  # usable ones in a trial, as in ``estimate_lag``


# Any gaze calculation, repeated on a recording


def read_image_size(session: Session) -> tuple[int, int]:
    """Return width and height of the camera image. The camera may not have used the requested size."""
    size = session.info.get("camera", {}).get("image_size_px")
    return tuple(size or session_config(session).get("webcam.frame_size_px"))


def uncalibrated_gaze(session: Session, model: GazeModel) -> FloatArray:
    """Return the gaze of any calculation for every recorded frame, whichever one was used live.

    Returns:
        Shape (n, 2). NaN where no open eyes were found, or where an older recording lacks the values.
    """
    samples = session.samples
    recorded = GazeModel(session_config(session).get("webcam.gaze_model"))
    if model is recorded and model is not GazeModel.FIXED_MOUTH:
        gaze = samples[["camera_x", "camera_y"]].to_numpy(np.float64)
    else:
        faces = [read_face(row) for row in samples.itertuples()]
        mouth = _learn_mouth(session, faces) if model is GazeModel.FIXED_MOUTH else None
        lost = (np.nan, np.nan)
        gaze = np.array([lost if f is None else repeat_gaze(f, model, mouth) for f in faces])
    return np.where(samples["tracking_valid"].to_numpy(bool)[:, None], gaze, np.nan)


def _learn_mouth(session: Session, faces: list[FaceMeasurement | None]) -> RestingMouth | None:
    """Find the resting mouth in the frames of the calibration, exactly as the application does."""
    visits = _find_visits(session, CALIBRATION).values()
    seen = [faces[row] for rows in visits for row in rows if faces[row] is not None]
    return RestingMouth.learn(seen, read_image_size(session))


def refit_calibration(
    session: Session, gaze: FloatArray, corrected: bool = True
) -> tuple[ScreenCalibration, CalibrationQuality]:
    """Calibrate any gaze with the recorded calibration, exactly as the application does.

    Without ``corrected``, the point that is shown before the error is measured is not used.
    """
    minimum = session_config(session).get("calibration.min_samples")
    calibration = fit_calibration(calibration_points(session, gaze, CALIBRATION), minimum)
    if corrected:
        calibration = repeat_correction(session, gaze, calibration, CORRECTION)
    return calibration, _measure_error(session, gaze, calibration, VALIDATION)


def repeat_correction(
    session: Session, gaze: FloatArray, calibration: ScreenCalibration, label: str
) -> ScreenCalibration:
    """Correct a calibration with a recorded point, exactly as the application does."""
    minimum = session_config(session).get("calibration.min_samples")
    for point in calibration_points(session, gaze, label):  # older recordings have none
        calibration, _ = correct_shift(calibration, point, minimum)
    return calibration


def _measure_error(
    session: Session, gaze: FloatArray, calibration: ScreenCalibration, label: str
) -> CalibrationQuality:
    config = session_config(session)
    return measure_quality(
        calibration,
        calibration_points(session, gaze, label),
        config.get("calibration.min_samples"),
        tuple(session.info["screen_mm"]),
        config.get("calibration.viewing_distance_mm"),
    )


def calibration_points(session: Session, gaze: FloatArray, label: str) -> list[CalibrationPoint]:
    """Collect the gaze at each point that was shown with this label."""
    points = []
    for position, rows in _find_visits(session, label).items():
        xy = gaze[rows]
        points.append(CalibrationPoint(position, xy[np.isfinite(xy).all(axis=1)]))
    return points


def _find_visits(session: Session, label: str) -> dict[tuple[float, float], Any]:
    """Return the rows of each point. If a point was shown again, only the last time counts."""
    shown = session.samples[["trial_id", "target_x", "target_y"]]
    # Nothing is recorded while the eyes move to a point, not even to the same point as before.
    pause_s = session_config(session).get("calibration.settle_s")
    paused = session.samples["timestamp_s"].diff() > pause_s
    visit = (shown.ne(shown.shift()).any(axis=1) | paused).cumsum()
    latest = {}
    for _, rows in shown[shown["trial_id"] == label].groupby(visit):
        latest[float(rows["target_x"].iloc[0]), float(rows["target_y"].iloc[0])] = rows.index
    return latest


# The gaze check


@dataclass(frozen=True)
class GazeQuality:
    """How well one gaze calculation works.

    Attributes:
        model: Name of the calculation.
        corrected: Whether the point before each trial corrects the gaze, as in the application.
        error_deg: Error after the calibration, mean over the recordings.
        later_deg: Error after the trials, mean over the recordings.
        distance_mm: Median distance between gaze and target in a trial, mean over the trials.
        sideways: Share of the target's sideways movement that the gaze follows, mean over the trials.
        vertical: The same for the vertical movement.
        vertical_by_trial: The same for each trial.
        result: Whether this reaches the goal, or why it could not be measured.
    """

    model: str
    corrected: bool
    error_deg: float
    later_deg: float
    distance_mm: float
    sideways: float
    vertical: float
    vertical_by_trial: tuple[float, ...]
    result: str


@dataclass(frozen=True)
class GazeCheck:
    """Result of one or more recordings.

    Attributes:
        simulated: True if no person was in front of the camera.
        sessions: Names of the recordings.
        n_trials: Number of trials.
        n_days: Number of days on which they were recorded.
        usable_share: Share of the frames in the trials with open eyes and the head in place.
        goal: What a calculation has to reach.
        enough: Whether there are as many trials and days as the goal needs.
        qualities: Two entries per gaze calculation, with and without the correction.
    """

    simulated: bool
    sessions: tuple[str, ...]
    n_trials: int
    n_days: int
    usable_share: float
    goal: str
    enough: bool
    qualities: tuple[GazeQuality, ...]


def plan_gaze_check(config: Config) -> list[TrialPlan]:
    """Return one slow trial without a task for each shape, as in the study."""
    return [
        TrialPlan(create_stimulus(config, shape, "slow"), config.get("stimulus.duration_s"), n_back=0)
        for shape in config.get("study.gaze_quality.trajectories")
    ]


def measure_following(
    time_s: FloatArray, gaze: FloatArray, target: FloatArray
) -> tuple[float, float]:
    """Return which share of the target's movement the gaze follows, sideways and vertically.

    1 means the whole movement, 0 means that the gaze does not depend on the target. The eyes are always a
    little late, so the target is first delayed until it fits best. The share is the slope of a straight
    line through gaze against target. Neither a constant shift nor noise of the gaze changes it.

    Args:
        time_s: Times of the frames, shape (n,).
        gaze: Gaze on the screen, shape (n, 2), NaN for frames that cannot be used.
        target: Target on the screen at these times, shape (n, 2).
    """
    lag = estimate_lag(time_s, gaze, target)
    seen_s = time_s - (0.0 if np.isnan(lag) else lag)
    usable = np.isfinite(gaze).all(axis=1) & (seen_s >= time_s[0])
    if usable.sum() < MIN_FRAMES:
        return np.nan, np.nan
    # Both directions at once, because they are not independent within an incomplete round.
    seen = [np.interp(seen_s[usable], time_s, target[:, axis]) for axis in (0, 1)]
    known = np.column_stack([*seen, np.ones(usable.sum())])
    slopes, *_ = np.linalg.lstsq(known, gaze[usable], rcond=None)
    return float(slopes[0, 0]), float(slopes[1, 1])


def _find_usable_frames(session: Session) -> Any:
    """Return True where the eyes are open and the head is in place, shape (n,).

    The head is only checked during the trials and at the points after them, as compared with its place at
    the last correction.
    """
    rules = {trial_id: read_head_rule(session, trial_id) for trial_id in session.trials["trial_id"]}
    rules[AFTERWARDS] = list(rules.values())[-1]
    usable = []
    for row in session.samples.itertuples():
        face, rule = read_face(row), rules.get(row.trial_id)
        moved = face is not None and rule is not None and find_head_correction(face, *rule)
        usable.append(bool(row.tracking_valid) and not moved)
    return np.array(usable)


def _measure_recording(
    session: Session, gaze: FloatArray, usable: Any, corrected: bool
) -> tuple[FloatArray, FloatArray]:
    """Measure one calculation on one recording.

    Returns:
        The errors after the calibration and after the trials in degrees, shape (2,). Then for each trial
        the distance to the target in millimetres and the followed shares, sideways and vertically, shape
        (n, 3).
    """
    samples, screen_mm = session.samples, np.array(session.info["screen_mm"], dtype=np.float64)
    onset_s = session_config(session).get("preprocessing.discard_onset_s")
    calibration, before = refit_calibration(session, gaze, corrected)
    in_place = np.where(usable[:, None], gaze, np.nan)
    trials = []
    for trial in session.trials.itertuples():
        if corrected:
            label = correction_label(trial.trial_id)
            calibration = repeat_correction(session, gaze, calibration, label)
        begin_s = trial.start_s + onset_s
        rows = samples[(samples["trial_id"] == trial.trial_id) & (samples["timestamp_s"] >= begin_s)]
        target = rows[["target_x", "target_y"]].to_numpy(np.float64)
        screen = calibration.to_screen(in_place[rows.index])
        followed = measure_following(rows["timestamp_s"].to_numpy(np.float64), screen, target)
        seen = np.isfinite(screen).all(axis=1)
        distance = np.linalg.norm((screen - target)[seen] * screen_mm, axis=1)
        trials.append([np.median(distance) if len(distance) else np.nan, *followed])
    try:
        later_deg = _measure_error(session, in_place, calibration, AFTERWARDS).accuracy_deg
    except CalibrationError:
        later_deg = np.nan
    return np.array([before.accuracy_deg, later_deg]), np.array(trials)


def _judge(later_deg: float, vertical: float, max_error_deg: float, min_vertical: float) -> str:
    if np.isnan(later_deg) or np.isnan(vertical):
        return "not measured: eyes or head were lost during a trial or after the last one"
    missing = []
    if vertical < min_vertical:
        missing.append("follows too little")
    if later_deg > max_error_deg:
        missing.append("too inaccurate")
    return " and ".join(missing) or "reaches the goal"


def evaluate_gaze_check(sessions: Sequence[Session]) -> GazeCheck:
    """Measure every gaze calculation on all trials of one or more recordings together."""
    names = tuple(session.info["session_id"] for session in sessions)
    if len(set(names)) < len(names):
        raise SessionError("The same recording was given twice")
    for session in sessions:
        if not session.info.get("gaze_check"):
            raise SessionError(f"{session.folder} is not a finished gaze check")
    config = session_config(sessions[-1])
    settings = config.get("study.gaze_quality")
    max_error_deg, min_vertical = config.get("calibration.max_error_deg"), settings["min_vertical"]
    usable = [_find_usable_frames(session) for session in sessions]
    in_trial = [s.samples["trial_id"].isin(s.trials["trial_id"]).to_numpy() for s in sessions]

    qualities = []
    for model in GazeModel:
        gaze = [uncalibrated_gaze(session, model) for session in sessions]
        for corrected in (True, False):
            try:
                measured = [
                    _measure_recording(*recording, corrected)
                    for recording in zip(sessions, gaze, usable, strict=True)
                ]
            except CalibrationError as error:
                reason = f"not measured: {error}"
                qualities.append(GazeQuality(model.value, corrected, *[np.nan] * 5, (), reason))
                continue
            error_deg, later_deg = np.mean([errors for errors, _ in measured], axis=0).tolist()
            trials = np.vstack([trials for _, trials in measured])
            distance_mm, sideways, vertical = trials.mean(axis=0).tolist()
            result = _judge(later_deg, vertical, max_error_deg, min_vertical)
            values = error_deg, later_deg, distance_mm, sideways, vertical
            by_trial = tuple(trials[:, 2].tolist())
            qualities.append(GazeQuality(model.value, corrected, *values, by_trial, result))

    n_trials = sum(len(session.trials) for session in sessions)
    n_days = len({name[:10] for name in names})  # they start with the date
    return GazeCheck(
        simulated=any(session.info["simulated"] for session in sessions),
        sessions=names,
        n_trials=n_trials,
        n_days=n_days,
        usable_share=float(np.concatenate([u[t] for u, t in zip(usable, in_trial)]).mean()),
        goal=f"follow {min_vertical:.0%} of the vertical movement, with an error of at most "
        f"{max_error_deg:.0f} degrees after the trials",
        enough=n_trials >= settings["min_trials"] and n_days >= settings["min_days"],
        qualities=tuple(qualities),
    )


def format_gaze_check(check: GazeCheck) -> str:
    """Return the result as text for the terminal."""

    def show(value: float, form: str, unit: str = "") -> str:
        return "-" if np.isnan(value) else f"{value:{form}}{unit}"

    lines = [
        "Gaze check: how well the gaze follows a target without a task",
        *(["SIMULATED GAZE - NOT A PERSON"] if check.simulated else []),
        f"Recorded: {check.n_trials} trials, days: {check.n_days}. Eyes open and head in place in "
        f"{check.usable_share:.0%} of the frames",
        f"Goal: {check.goal}",
        "",
        f"{'':<26}{'error after':>23}{'distance':>11}{'followed share':>27}",
        f"{'gaze calculation':<26}{'calibration':>12}{'trials':>11}{'to target':>11}"
        f"{'sideways':>10}{'vertical':>10}{'range':>13}  {'result' if check.enough else 'so far'}",
    ]
    for q in check.qualities:
        shares = q.vertical_by_trial if np.isfinite(q.vertical) else ()
        lines.append(
            f"{q.model if q.corrected else '  without correction':<26}"
            f"{show(q.error_deg, '.1f', ' deg'):>12}{show(q.later_deg, '.1f', ' deg'):>11}"
            f"{show(q.distance_mm, '.0f', ' mm'):>11}"
            f"{show(q.sideways, '.0%'):>10}{show(q.vertical, '.0%'):>10}"
            f"{f'{min(shares):.0%} to {max(shares):.0%}' if shares else '-':>13}  {q.result}"
        )
    if not check.enough:
        lines += ["", "This is no verdict yet. The goal needs more trials, on more than one day."]
    return "\n".join(lines)
