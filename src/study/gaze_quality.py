"""Speech check: how far does the gaze point move when a person speaks?

In the study behind the dataset, people spoke in every high workload trial and were silent in every low one.
The paper's gaze calculation finds the head position from six points of the face, three of which are the chin
and the corners of the mouth. Speaking alone could therefore move the gaze point and look like workload.

In the check, a person looks at digits in the middle of the screen, silent and saying them aloud in turn.
The eyes stay where they are, so every movement of the gaze point that goes with the mouth is an error. It
is measured in three steps:

1. The recorded lips show when the person spoke each digit.
2. The shift of a digit is the largest distance, during this movement, between the gaze point and the
   straight line from its place just before to its place just after. The line removes slow drifts.
3. Gaze from a webcam is never still. The same is therefore measured in silence, at the same moments after a
   digit appeared, and the mean square is subtracted. The result is the root of the rest. Unlike an average
   or a median, it does not hide a few large shifts.

Frames around a blink are left out: eyelids disturb the gaze whether a person speaks or not.

All gaze calculations are compared on the same recording, each with its own calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from src.app import SpeechPeriod
from src.config import Config
from src.contracts import FaceMeasurement, FloatArray
from src.eye_tracking.calibration import (
    CalibrationError,
    CalibrationPoint,
    CalibrationQuality,
    ScreenCalibration,
    correct_shift,
    find_calibration_objection,
    fit_calibration,
    measure_quality,
)
from src.eye_tracking.gaze_estimation import GazeModel, RestingMouth, repeat_gaze
from src.recording import (
    CALIBRATION,
    CORRECTION,
    VALIDATION,
    Session,
    SessionError,
    read_face,
    session_config,
)

SMOOTHING_FRAMES = 3
MOVING_SHARE = 0.25  # the mouth moves while it is this far from rest, as a share of its largest distance
PAUSE_S = 0.2  # shorter rests belong to the same word
BASELINE_S = 0.2  # before and after the movement
MIN_FRAMES = 3  # in each of the three parts
BLINK_SHARE = 0.85  # below this share of the person's usual eye opening
BLINK_MARGIN_FRAMES = 2
RESAMPLES = 10_000


@dataclass(frozen=True)
class MouthMovement:
    """Largest movement of the lips after one digit: millimetres from rest, and seconds."""

    size_mm: float
    start_s: float
    end_s: float


@dataclass(frozen=True)
class SpeechShift:
    """How far a spoken digit moves the gaze point of one calculation.

    Attributes:
        model: Name of the gaze calculation.
        error_deg: Error of its calibration.
        shift_mm: The shift on the screen, without the movement that also happens in silence.
        low_mm, high_mm: 95% interval of ``shift_mm``, from drawing digits at random.
        vertical_mm, horizontal_mm: The same for one direction only.
        n_digits: Digits that could be measured, in the condition with fewer of them.
        result: "passes", "fails", or why neither can be said.
    """

    model: str
    error_deg: float
    shift_mm: float
    low_mm: float
    high_mm: float
    vertical_mm: float
    horizontal_mm: float
    n_digits: int
    result: str


@dataclass(frozen=True)
class SpeechCheck:
    """Result of one recording.

    Attributes:
        simulated: True if no person was in front of the camera.
        limit_mm: Largest accepted shift.
        n_digits: Digits shown in each of the two conditions.
        spoken, silent: Digits with a movement of the mouth, in both conditions.
        spoken_mm, silent_mm: Median size of the movement of the mouth, in both conditions.
        objection: Why the recording does not count, or an empty string.
        shifts: One entry per gaze calculation.
    """

    simulated: bool
    limit_mm: float
    n_digits: int
    spoken: int
    silent: int
    spoken_mm: float
    silent_mm: float
    objection: str
    shifts: tuple[SpeechShift, ...]


def plan_speech_check(config: Config) -> list[SpeechPeriod]:
    """Return silent and speaking periods in turn. The digits are the same in every check."""
    settings = config.get("study.speech_check")
    rng = np.random.default_rng(config.get("random_seed"))
    periods = []
    for number in range(settings["periods"]):
        speaking = number % 2 == 1
        label = f"{'speaking' if speaking else 'silent'}-{number // 2 + 1}"
        digits = _draw_digits(rng, settings["digits_per_period"])
        times = settings["digit_s"], settings["lead_s"]
        periods.append(SpeechPeriod(label, speaking, digits, *times))
    return periods


def _draw_digits(rng: np.random.Generator, count: int) -> tuple[int, ...]:
    """Draw each digit equally often, as far as possible, and never the same twice in a row."""
    digits: list[int] = []
    while len(digits) < count:
        block = rng.permutation(10)
        if digits and block[0] == digits[-1]:
            block = np.roll(block, 1)
        digits += block.tolist()
    return tuple(digits[:count])


# Gaze of all calculations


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
    session: Session, gaze: FloatArray
) -> tuple[ScreenCalibration, CalibrationQuality]:
    """Calibrate any gaze with the recorded calibration, exactly as the application does."""
    config = session_config(session)
    minimum = config.get("calibration.min_samples")
    calibration = fit_calibration(_calibration_points(session, gaze, CALIBRATION), minimum)
    for point in _calibration_points(session, gaze, CORRECTION):  # older recordings have none
        calibration, _ = correct_shift(calibration, point, minimum)
    quality = measure_quality(
        calibration,
        _calibration_points(session, gaze, VALIDATION),
        minimum,
        tuple(session.info["screen_mm"]),
        config.get("calibration.viewing_distance_mm"),
    )
    return calibration, quality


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


def _calibration_points(session: Session, gaze: FloatArray, label: str) -> list[CalibrationPoint]:
    """Collect the gaze at each point."""
    points = []
    for position, rows in _find_visits(session, label).items():
        xy = gaze[rows]
        points.append(CalibrationPoint(position, xy[np.isfinite(xy).all(axis=1)]))
    return points


def _find_blinks(session: Session) -> Any:
    """Return True for the frames of a blink and the ones next to it, shape (n,)."""
    openness = session.samples["confidence"].to_numpy(np.float64)
    closing = ~(openness >= BLINK_SHARE * np.nanmedian(openness))
    return np.convolve(closing, np.ones(2 * BLINK_MARGIN_FRAMES + 1), mode="same") > 0


# The shift of one digit


def _smooth(values: FloatArray) -> FloatArray:
    """Average neighboring frames. The result is two frames shorter."""
    return sliding_window_view(values, SMOOTHING_FRAMES, axis=0).mean(axis=-1)


def read_mouth(session: Session) -> FloatArray:
    """Return the opening and the width of the mouth in millimetres for every frame, shape (n, 2).

    Both are needed: some vowels open the mouth, others only round or spread the lips.
    """
    s = session.samples
    width_px = np.hypot(
        s["left_mouth_corner_x"] - s["right_mouth_corner_x"],
        s["left_mouth_corner_y"] - s["right_mouth_corner_y"],
    )
    mm_per_px = s["head_z"] / read_image_size(session)[0]
    return np.column_stack([s["mouth_open"], width_px * mm_per_px]).astype(np.float64)


def find_mouth_movement(time_s: FloatArray, mouth_mm: FloatArray) -> MouthMovement | None:
    """Find when the lips left their usual position, or None if they were hardly seen.

    Args:
        time_s: Times of the frames after one digit, shape (n,).
        mouth_mm: Opening and width of the mouth, shape (n, 2). NaN without a face.
    """
    seen = np.isfinite(mouth_mm).all(axis=1)
    if seen.sum() < len(seen) / 2 or seen.sum() < 2 * SMOOTHING_FRAMES:
        return None
    time_s, mouth_mm = _smooth(time_s[seen]), _smooth(mouth_mm[seen])
    distance = np.linalg.norm(mouth_mm - np.median(mouth_mm, axis=0), axis=1)
    peak = int(distance.argmax())
    moving = np.flatnonzero(distance >= MOVING_SHARE * distance[peak])
    words = np.split(moving, np.flatnonzero(np.diff(time_s[moving]) > PAUSE_S) + 1)
    word = next(word for word in words if peak in word)
    return MouthMovement(float(distance[peak]), float(time_s[word[0]]), float(time_s[word[-1]]))


def find_shift(time_s: FloatArray, gaze: FloatArray, start_s: float, end_s: float) -> FloatArray:
    """Measure how far the gaze leaves the line between its places before and after a movement.

    Args:
        time_s: Times of the frames, shape (n,).
        gaze: Gaze on the screen, shape (n, 2), NaN for frames that cannot be used.
        start_s: Start of the movement.
        end_s: End of the movement.

    Returns:
        The largest distance, and the largest one in vertical and in horizontal direction, in the unit of
        ``gaze``. NaN if too few frames can be used.
    """
    seen = np.isfinite(gaze).all(axis=1)
    before = seen & (time_s >= start_s - BASELINE_S) & (time_s < start_s)
    during = seen & (time_s >= start_s) & (time_s <= end_s)
    after = seen & (time_s > end_s) & (time_s <= end_s + BASELINE_S)
    if min(before.sum(), during.sum(), after.sum()) < MIN_FRAMES:
        return np.full(3, np.nan)
    times = [time_s[part].mean() for part in (before, after)]
    places = np.array([gaze[part].mean(axis=0) for part in (before, after)])
    line = [np.interp(time_s[during], times, places[:, axis]) for axis in (0, 1)]
    away = _smooth(gaze[during] - np.column_stack(line))
    horizontal, vertical = np.abs(away).max(axis=0)
    return np.array([np.linalg.norm(away, axis=1).max(), vertical, horizontal])


def subtract_silence(spoken: FloatArray, silent: FloatArray) -> FloatArray:
    """Return the root mean square of the shifts beyond what silence shows, along the last axis."""
    rest = (spoken**2).mean(axis=-1) - (silent**2).mean(axis=-1)
    return np.sqrt(np.maximum(rest, 0.0))


def _draw_again(rng: np.random.Generator, values: FloatArray) -> FloatArray:
    return values[rng.integers(0, len(values), (RESAMPLES, len(values)))]


# The whole check


@dataclass(frozen=True, eq=False)
class _Digit:
    """One digit on the screen: the frames of its whole period, when it appeared, what the mouth did."""

    frames: Any
    shown_s: float
    movement: MouthMovement | None

    @property
    def size_mm(self) -> float:
        return 0.0 if self.movement is None else self.movement.size_mm


def _read_digits(session: Session, speaking: bool) -> list[_Digit]:
    labels = session.samples["trial_id"].to_numpy()
    time_s = session.samples["timestamp_s"].to_numpy(np.float64)
    mouth_mm = read_mouth(session)
    digits = []
    for period in session.info["speech_check"]:
        if period["speaking"] != speaking:
            continue
        frames = np.flatnonzero(labels == period["label"])
        ends = [*period["shown_s"][1:], period["end_s"]]
        for shown_s, end_s in zip(period["shown_s"], ends, strict=True):
            own = frames[(time_s[frames] >= shown_s) & (time_s[frames] < end_s)]
            digits.append(_Digit(frames, shown_s, find_mouth_movement(time_s[own], mouth_mm[own])))
    return digits


def _measure_digits(
    session: Session, gaze_mm: FloatArray, spoken: list[_Digit], silent: list[_Digit], least_mm: float
) -> tuple[FloatArray, FloatArray]:
    """Return the shifts of the spoken digits, and the same measure at the same moments in silence.

    Each has the shape (3, number of digits that could be measured), see ``find_shift``.
    """
    time_s = session.samples["timestamp_s"].to_numpy(np.float64)
    shifts: tuple[list[FloatArray], list[FloatArray]] = ([], [])
    for digit, quiet in zip(spoken, silent, strict=True):
        if digit.movement is None or digit.size_mm < least_mm:
            continue
        for shown, results in zip((digit, quiet), shifts):
            later = shown.shown_s - digit.shown_s
            span = (digit.movement.start_s + later, digit.movement.end_s + later)
            results.append(find_shift(time_s[shown.frames], gaze_mm[shown.frames], *span))
    arrays = [np.array(results).reshape(-1, 3).T for results in shifts]
    return tuple(a[:, np.isfinite(a[0])] for a in arrays)


def _judge_mouth(spoken: FloatArray, silent: FloatArray, settings: dict[str, Any]) -> str:
    """Return why the person did not do what the check needs, or an empty string."""
    moved, needed = int(spoken.sum()), settings["min_digits"]
    if moved < needed:
        return f"the mouth moved with only {moved} of {len(spoken)} spoken digits, {needed} are needed"
    if silent.mean() > settings["max_moved_in_silence"]:
        return f"the mouth also moved with {silent.sum()} of {len(silent)} silent digits"
    return ""


def judge_shift(size: float, low: float, high: float, limit: float, harmful: float) -> str:
    """Compare a shift with the limit, unless its interval leaves room for a harmless and a harmful one."""
    if low <= limit and high >= harmful:
        return "unclear, the gaze is too noisy"
    return "passes" if size <= limit else "fails"


def evaluate_speech_check(session: Session) -> SpeechCheck:
    """Measure the shift of every gaze calculation in a recorded speech check."""
    if "speech_check" not in session.info:
        raise SessionError(f"{session.folder} is not a speech check")
    config = session_config(session)
    settings = config.get("study.speech_check")
    if len(session.info["speech_check"]) < settings["periods"]:
        raise SessionError(f"The speech check in {session.folder} was stopped before its end")

    spoken, silent = _read_digits(session, True), _read_digits(session, False)
    sizes = [np.array([digit.size_mm for digit in digits]) for digits in (spoken, silent)]
    moved = [size >= settings["min_mouth_mm"] for size in sizes]
    screen_mm = np.array(session.info["screen_mm"], dtype=np.float64)
    limit_mm, harmful_mm = (
        settings[key] * float(screen_mm[1]) for key in ("max_shift", "harmful_shift")
    )
    blinks = _find_blinks(session)

    def measure(model: GazeModel) -> SpeechShift:
        gaze = uncalibrated_gaze(session, model)
        try:
            calibration, quality = refit_calibration(session, gaze)
        except CalibrationError as error:
            return SpeechShift(model.value, *[np.nan] * 6, 0, f"no calibration: {error}")
        gaze_mm = calibration.to_screen(gaze) * screen_mm
        gaze_mm[blinks] = np.nan
        shifts = _measure_digits(session, gaze_mm, spoken, silent, settings["min_mouth_mm"])
        measured, needed = min(part.shape[1] for part in shifts), settings["min_digits"]
        values = np.full(5, np.nan)
        if measured:
            size, vertical, horizontal = subtract_silence(*shifts)
            rng = np.random.default_rng(config.get("random_seed"))
            drawn = subtract_silence(*(_draw_again(rng, part[0]) for part in shifts))
            values = np.array([size, *np.percentile(drawn, [2.5, 97.5]), vertical, horizontal])
        result = find_calibration_objection(quality, config.get("calibration.max_error_deg"))
        if not result and measured < needed:
            result = f"only {measured} of {len(spoken)} digits could be measured, {needed} are needed"
        if not result:
            result = judge_shift(*values[:3], limit_mm, harmful_mm)
        return SpeechShift(model.value, quality.accuracy_deg, *values.tolist(), measured, result)

    return SpeechCheck(
        simulated=bool(session.info["simulated"]),
        limit_mm=limit_mm,
        n_digits=len(spoken),
        spoken=int(moved[0].sum()),
        silent=int(moved[1].sum()),
        spoken_mm=float(np.median(sizes[0])),
        silent_mm=float(np.median(sizes[1])),
        objection=_judge_mouth(*moved, settings),
        shifts=tuple(measure(model) for model in GazeModel),
    )


def _mm(value: float) -> str:
    return "-" if np.isnan(value) else f"{value:.0f} mm"


def format_speech_check(check: SpeechCheck) -> str:
    """Return the result as text for the terminal."""
    lines = [
        "Speech check: how far a spoken digit moves the gaze point",
        *(["SIMULATED GAZE - NOT A PERSON"] if check.simulated else []),
        f"Mouth: moved with {check.spoken} of {check.n_digits} spoken digits "
        f"(typically {check.spoken_mm:.1f} mm) and with {check.silent} of {check.n_digits} silent ones "
        f"({check.silent_mm:.1f} mm)",
        f"Limit: {check.limit_mm:.0f} mm",
        "",
        f"{'gaze calculation':<26}{'calibration':>12}{'shift':>8}{'95% interval':>18}"
        f"{'vertical':>10}{'sideways':>10}  result",
    ]
    for s in check.shifts:
        error = "-" if np.isnan(s.error_deg) else f"{s.error_deg:.1f} deg"
        interval = "-" if np.isnan(s.low_mm) else f"{s.low_mm:.0f} to {s.high_mm:.0f} mm"
        lines.append(
            f"{s.model:<26}{error:>12}{_mm(s.shift_mm):>8}{interval:>18}"
            f"{_mm(s.vertical_mm):>10}{_mm(s.horizontal_mm):>10}  "
            f"{'does not count' if check.objection else s.result}"
        )
    if check.objection:
        lines += ["", f"The check does not count: {check.objection}. Please repeat it."]
    return "\n".join(lines)
