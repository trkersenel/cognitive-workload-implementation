"""Runs a webcam session: camera check, calibration, pursuit trials or digits to read, recording.

Everything here runs in the main thread, once per displayed image. The camera has its own thread inside
the feed. All times come from one monotonic clock.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from src.config import Config
from src.contracts import FaceMeasurement, FloatArray, GazeSample, TrajectoryType
from src.evaluation.live_models import LiveModel, load_live_models
from src.eye_tracking.calibration import (
    CalibrationError,
    CalibrationPoint,
    CalibrationQuality,
    ScreenCalibration,
    correct_shift,
    find_calibration_objection,
    fit_calibration,
    load_calibration,
    measure_quality,
    save_calibration,
)
from src.eye_tracking.feeds import GazeFeed, Observation
from src.eye_tracking.gaze_estimation import GazeModel, RestingMouth, repeat_gaze
from src.eye_tracking.head_position import (
    HeadLimits,
    HeadPlace,
    average_place,
    find_head_correction,
    share_in_place,
)
from src.performance import ResourceMeter
from src.realtime import Indicator, MonitorState, WorkloadMonitor
from src.recording import (
    AFTERWARDS,
    CALIBRATION,
    CORRECTION,
    VALIDATION,
    SessionWriter,
    correction_label,
)
from src.stimulus import Stimulus
from src.synchronization import TargetTrack
from src.visualization.dashboard import (
    KEY_SPACE,
    QUIT_KEYS,
    Display,
    ScreenInfo,
    TrialView,
    draw_digit,
    draw_head_guide,
    draw_message,
    draw_target,
    draw_trial,
    new_canvas,
)

logger = logging.getLogger(__name__)

CENTER = (0.5, 0.5)
TRAIL_SAMPLES = 45
RECENT_SAMPLES = 90
STALLED_AFTER_S = 1.0
MIN_SHARE_IN_PLACE = 0.8  # of the calibration, as for the valid samples of a window


class SessionCancelled(Exception):
    """The user pressed Escape or q."""


@dataclass(frozen=True)
class TrialPlan:
    """One trial to run. ``n_back`` is what the experimenter states, never a prediction."""

    stimulus: Stimulus
    duration_s: float
    n_back: int | None = None


@dataclass(frozen=True)
class SpeechPeriod:
    """One part of the speech check: digits shown one after the other at the same point.

    The picture is the same in every period. Only the instruction differs. ``lead_s`` is the time before
    the first digit, in which the eyes arrive at the point.
    """

    label: str
    speaking: bool
    digits: tuple[int, ...]
    digit_s: float
    lead_s: float


@dataclass(frozen=True)
class ShownPoint:
    """What the camera saw while the person looked at one point."""

    screen_xy: tuple[float, float]
    observations: list[Observation]

    @property
    def faces(self) -> list[FaceMeasurement]:
        return [o.face for o in self.observations if o.face is not None]


class SessionRunner:
    """Runs one session.

    Args:
        config: Project configuration.
        feed: Source of gaze.
        display: Where to draw.
        writer: Open session recording.
        screen: Size of the screen.
        live_models: Folder with the prepared models, or None for a session without workload estimates.
        calibration_path: Where the latest calibration is kept.
        reuse_calibration: Use the stored calibration instead of making a new one.
        clock: Monotonic clock, shared with the feed.
    """

    def __init__(
        self,
        config: Config,
        feed: GazeFeed,
        display: Display,
        writer: SessionWriter,
        screen: ScreenInfo,
        live_models: Path | None,
        calibration_path: Path,
        reuse_calibration: bool = False,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.config = config
        self.feed = feed
        self.display = display
        self.writer = writer
        self.screen = screen
        self.calibration: ScreenCalibration | None = None
        self.quality: CalibrationQuality | None = None
        self.head_place: HeadPlace | None = None
        self.models: list[LiveModel] = []
        self.other_errors: dict[str, float] = {}  # degrees, of the gaze calculations not used live
        self._live_models = live_models
        self._calibration_path = calibration_path
        self._reuse_calibration = reuse_calibration
        self._clock = clock
        self._empty = new_canvas(display.size_px)
        self._canvas = self._empty.copy()
        self._face: FaceMeasurement | None = None
        self._head_limits = HeadLimits(**config.get("calibration.head_limits"))
        self._return_limits = HeadLimits(**config.get("calibration.head_return_limits"))
        self._recent: deque[GazeSample] = deque(maxlen=RECENT_SAMPLES)
        writer.info.update(
            source=feed.source,
            simulated=feed.source != "webcam",
            config=config.to_dict(),
            config_sha256=config.sha256(),
            screen_px=screen.size_px,
            screen_mm=screen.size_mm,
            screen_measured=screen.measured,
            feedback_visible=config.get("realtime.show_feedback"),
        )

    def run(self, plans: Sequence[TrialPlan]) -> None:
        """Run a session of trials. Raises ``SessionCancelled`` if the user stops it."""
        with self._prepared():
            self._run_trials(plans)

    def check_gaze(self, plans: Sequence[TrialPlan]) -> None:
        """Run a session of trials, then show the points of the validation once more.

        They follow the last trial at once, so that the correction before it is as old as at its end.
        """
        points = self.config.get("calibration.validation_points")
        with self._prepared():
            self._run_trials(plans, f"After the last trial, look at {len(points)} more points.")
            self._show_points(points, AFTERWARDS)
            self.writer.info["gaze_check"] = "finished"

    def check_speech(self, periods: Sequence[SpeechPeriod]) -> None:
        """Record the gaze at a still point, silent and speaking, instead of trials."""
        finished: list[dict[str, Any]] = []
        self.writer.info["speech_check"] = finished
        with self._prepared():
            for number, period in enumerate(periods, start=1):
                part = f"Part {number} of {len(periods)}"
                if period.speaking:
                    task = [
                        f"{part}: SPEAK",
                        "Digits appear in the middle. Look at them and say each new one aloud at once.",
                        "Use your own language and your normal voice. Keep your head still.",
                    ]
                else:
                    task = [
                        f"{part}: BE SILENT",
                        "Digits appear in the middle. Only look at them, with your mouth closed.",
                        "Keep your head still.",
                    ]
                task.append("SPACE: start     ESC: quit")
                self._place_head(self.head_place, self._return_limits, task)
                finished.append(self._show_digits(period))
                self.writer.save()

    @contextmanager
    def _prepared(self) -> Iterator[None]:
        """Calibrate before a session, and store the use of resources however it ends."""
        meter = ResourceMeter()
        try:
            self._welcome()
            self._calibrate()
            yield
        finally:
            self.writer.info["resources"] = meter.read()
            self.writer.info["camera"] = self.feed.describe()

    # One displayed image and one recorded sample

    def _show(self) -> int:
        """Show the canvas, clear it for the next image and return the pressed key."""
        key = self.display.show(self._canvas)
        np.copyto(self._canvas, self._empty)
        if key in QUIT_KEYS:
            raise SessionCancelled
        return key

    def _poll(self) -> list[Observation]:
        observations = self.feed.poll()
        self._recent.extend(observation.sample for observation in observations)
        if observations:
            self._face = observations[-1].face
        return observations

    def _record(
        self,
        label: str,
        observation: Observation,
        screen: GazeSample | None,
        target: tuple[float, float],
    ) -> None:
        sample = observation.sample
        latency = self._clock() - sample.timestamp_s
        self.writer.write_sample(
            label, sample, screen, target, observation.gaze_latency_s, latency, observation.face
        )

    def _camera_status(self) -> tuple[float, float]:
        """Return frame rate and share of valid samples over the last three seconds."""
        if len(self._recent) < 3 or self._silence_s() > STALLED_AFTER_S:
            return 0.0, 0.0
        span = self._recent[-1].timestamp_s - self._recent[0].timestamp_s
        return (len(self._recent) - 1) / span, sum(s.valid for s in self._recent) / len(self._recent)

    def _silence_s(self) -> float:
        """Return the time since the last camera frame."""
        return self._clock() - self._recent[-1].timestamp_s if self._recent else float("inf")

    def _pause(self, lines: Sequence[str], keys: Sequence[int] = (KEY_SPACE,)) -> int:
        """Show a message until one of the keys is pressed."""
        self.feed.look_at(lambda _: np.array(CENTER))
        while True:
            fps, valid = self._camera_status()
            status = f"camera {fps:.0f} frames/s, eyes found in {valid:.0%} of frames"
            draw_message(self._canvas, [*lines, "", status], self.feed.preview)
            key = self._show()
            self._poll()
            if key in keys:
                return key

    def _place_head(self, place: HeadPlace, limits: HeadLimits, lines: Sequence[str]) -> None:
        """Show the outline of the head until it is filled and the space bar is pressed."""
        self.feed.look_at(lambda _: np.array(CENTER))
        while True:
            if self._face is None or self._silence_s() > STALLED_AFTER_S:
                head, correction = None, "no face found"
            else:
                head = average_place([self._face])
                correction = find_head_correction(self._face, place, limits)
            draw_head_guide(self._canvas, lines, self.feed.preview, place, head, correction)
            key = self._show()
            self._poll()
            if key == KEY_SPACE and not correction:
                return

    def _welcome(self) -> None:
        camera = self.feed.describe().get("camera")
        source = camera if self.feed.source == "webcam" else "SIMULATED GAZE - NOT A PERSON"
        self._pause(
            [
                "Cognitive workload from eye movements",
                "Experimental research software. Not a medical or safety device.",
                f"Source: {source}",
                "Sit about 55 cm from the screen, with light on your face, and keep your head still.",
                "SPACE: continue     ESC: quit",
            ]
        )

    # Calibration

    def _calibration_context(self) -> dict[str, object]:
        return {
            "source": self.feed.source,
            "screen_px": list(self.screen.size_px),
            "camera": self.feed.describe().get("camera"),
            "frame_size_px": self.config.get("webcam.frame_size_px"),
            "pose_fit": self.config.get("webcam.pose_fit"),
            "gaze_model": self.config.get("webcam.gaze_model"),
        }

    def _calibrate(self) -> None:
        context = self._calibration_context()
        if self._reuse_calibration:
            self.calibration, self.quality, self.head_place = load_calibration(
                self._calibration_path, context
            )
        while self.calibration is None or self.quality is None:
            self._place_head(
                HeadPlace(**self.config.get("calibration.head_start")),
                HeadLimits(**self.config.get("calibration.head_start_limits")),
                [
                    "Calibration: fill the dashed outline with your head, then sit comfortably.",
                    "If you can, rest your head against something. Keep your chin free.",
                    "Look at each point until it disappears. Move only your eyes, not your head.",
                    "SPACE: start     ESC: quit",
                ],
            )
            try:
                self._measure_calibration()
            except CalibrationError as error:
                logger.warning("Calibration failed: %s", error)
                self._pause(["Calibration failed", str(error), "SPACE: try again     ESC: quit"])
                continue
            if self._pause(self._describe_quality(), (KEY_SPACE, ord("r"))) == ord("r"):
                self.calibration = None
        save_calibration(
            self._calibration_path, self.calibration, self.quality, self.head_place, context
        )
        self.models = self._load_models()
        if self._objection():
            missing = "workload estimates"
            if self._live_models is None:
                missing = f"verdict on {self.config.get('webcam.gaze_model')}"
            logger.warning("No %s: %s", missing, self._objection())
        self.writer.info["calibration"] = {
            **asdict(self.quality),
            "objection": self._objection(),
            "head": asdict(self.head_place),
            "mapping": self.calibration.to_dict(),
        }
        self.writer.info["models"] = {
            model.name: {
                "usable": model.estimator is not None,
                "reason": model.reason,
                "validation": None if model.validation is None else asdict(model.validation),
            }
            for model in self.models
        }
        self.writer.save()

    def _objection(self) -> str:
        return find_calibration_objection(
            self.quality, self.config.get("calibration.max_error_deg")
        )

    def _load_models(self) -> list[LiveModel]:
        if self._live_models is None:
            return []
        noise, objection = self.quality.sample_noise, self._objection()
        return load_live_models(self._live_models, self.config, noise, objection)

    def _measure_calibration(self) -> None:
        points = [
            self._show_points(self.config.get("calibration.points"), CALIBRATION),
            # As before each trial, so that the error is measured under the same conditions.
            self._show_points([CENTER], CORRECTION),
            self._show_points(self.config.get("calibration.validation_points"), VALIDATION),
        ]
        live = GazeModel(self.config.get("webcam.gaze_model"))
        calibration, quality = self._fit(live, *points)
        faces = [face for part in points for point in part for face in point.faces]
        place = average_place(faces)
        if share_in_place(faces, place, self._head_limits) < MIN_SHARE_IN_PLACE:
            raise CalibrationError("Your head moved. Please keep it still until the last point")
        self.calibration, self.quality, self.head_place = calibration, quality, place
        self.other_errors = {}
        if self._live_models is None:  # a check, which compares all gaze calculations afterwards
            for model in GazeModel:
                try:
                    if model is not live:
                        self.other_errors[model.value] = self._fit(model, *points)[1].accuracy_deg
                except CalibrationError:
                    pass  # simulated gaze has no face to compute it from

    def _fit(
        self,
        model: GazeModel,
        shown: Sequence[ShownPoint],
        again: Sequence[ShownPoint],
        checks: Sequence[ShownPoint],
    ) -> tuple[ScreenCalibration, CalibrationQuality]:
        """Calibrate one gaze calculation and measure its error."""
        minimum = self.config.get("calibration.min_samples")
        mouth = None
        if model is GazeModel.FIXED_MOUTH:
            size = self.feed.describe().get("image_size_px") or self.config.get("webcam.frame_size_px")
            mouth = RestingMouth.learn([face for point in shown for face in point.faces], size)
        calibration = fit_calibration(self._read_points(shown, model, mouth), minimum)
        calibration.mouth = mouth
        [center] = self._read_points(again, model, mouth)
        calibration, _ = correct_shift(calibration, center, minimum)
        quality = measure_quality(
            calibration,
            self._read_points(checks, model, mouth),
            minimum,
            self.screen.size_mm,
            self.config.get("calibration.viewing_distance_mm"),
        )
        return calibration, quality

    def _read_points(
        self, shown: Sequence[ShownPoint], model: GazeModel, mouth: RestingMouth | None
    ) -> list[CalibrationPoint]:
        """Return the valid gaze of a calculation at each point."""
        # The camera delivers the gaze of the configured calculation, but with a moving mouth.
        measured = mouth is None and model.value == self.config.get("webcam.gaze_model")
        points = []
        for point in shown:
            valid = [o for o in point.observations if o.sample.valid]
            if measured:
                gaze = [(o.sample.x, o.sample.y) for o in valid]
            else:
                gaze = [repeat_gaze(o.face, model, mouth) for o in valid]
            xy = np.array(gaze, dtype=np.float64).reshape(-1, 2)
            points.append(CalibrationPoint(point.screen_xy, xy[np.isfinite(xy).all(axis=1)]))
        return points

    def _correct_gaze(
        self, trial_id: str, lines: Sequence[str]
    ) -> tuple[ScreenCalibration, HeadPlace]:
        """Let the person look at one point right before a trial, and correct the gaze with it.

        Returns:
            The calibration for this trial, and the head position it holds for.
        """
        minimum = self.config.get("calibration.min_samples")
        live = GazeModel(self.config.get("webcam.gaze_model"))
        problem: list[str] = []
        while True:
            self._place_head(self.head_place, self._return_limits, [*problem, *lines])
            [shown] = self._show_points([CENTER], correction_label(trial_id))
            [point] = self._read_points([shown], live, self.calibration.mouth)
            try:
                calibration, shift = correct_shift(self.calibration, point, minimum)
            except CalibrationError as error:
                logger.warning("Correction before trial %s failed: %s", trial_id, error)
                problem = [str(error)]
                continue
            place = average_place(shown.faces)
            corrections = self.writer.info.setdefault("corrections", {})
            corrections[trial_id] = {"shift": shift, "head": asdict(place)}
            return calibration, place

    def _show_points(self, positions: Sequence[Sequence[float]], label: str) -> list[ShownPoint]:
        settle = self.config.get("calibration.settle_s")
        total = settle + self.config.get("calibration.collect_s")
        points = []
        for x, y in positions:
            self.feed.look_at(lambda _, xy=(x, y): np.array(xy))
            started = self._clock()
            point = ShownPoint((x, y), [])
            while (elapsed := self._clock() - started) < total:
                draw_target(self._canvas, (x, y), elapsed / total)
                self._show()
                for observation in self._poll():
                    if started + settle <= observation.sample.timestamp_s <= started + total:
                        self._record(label, observation, None, (x, y))
                        point.observations.append(observation)
            points.append(point)
        return points

    def _describe_quality(self) -> list[str]:
        q = self.quality
        errors = [
            f"Average error {q.accuracy_mm:.0f} mm ({q.accuracy_deg:.1f} degrees), "
            f"noise {q.sample_noise:.1%} of the screen width"
        ]
        if self.other_errors:
            others = [f"{name} {error:.1f}" for name, error in self.other_errors.items()]
            errors.append(f"Other gaze calculations: {', '.join(others)} degrees")
        if self._objection():
            limit = self.config.get("calibration.max_error_deg")
            if self._live_models is None:
                model = self.config.get("webcam.gaze_model")
                rule, skip = f"{model} needs an error below {limit:.0f} degrees.", "anyway"
            else:
                rule = f"Workload is only estimated below {limit:.0f} degrees."
                skip = "without workload estimates"
            return [
                "Calibration too inaccurate, please repeat it",
                *errors,
                rule,
                "Keep your head still, look at the center of each point, and avoid light from behind.",
                f"R: repeat     SPACE: continue {skip}     ESC: quit",
            ]
        lines = ["Calibration result", *errors]
        for model in self._load_models():
            if model.estimator is None:
                lines.append(f"{model.name}: not usable, {model.reason}")
            else:
                lines.append(f"{model.name}: usable, {_evidence(model)}")
        return [*lines, "SPACE: continue     R: repeat     ESC: quit"]

    # Speech check

    def _show_digits(self, period: SpeechPeriod) -> dict[str, Any]:
        """Show the digits of one period, record the gaze, and return what was shown when."""
        self.feed.look_at(lambda _: np.array(CENTER))
        self._poll()  # samples from before the period
        started = self._clock()
        shown_s: list[float] = []
        while (elapsed := self._clock() - started - period.lead_s) < (
            len(period.digits) * period.digit_s
        ):
            number = min(int(elapsed // period.digit_s), len(period.digits) - 1)
            if number < 0:
                draw_target(self._canvas, CENTER)
            else:
                draw_digit(self._canvas, period.digits[number])
            self._show()
            while len(shown_s) <= number:
                shown_s.append(self._clock())
            for observation in self._poll():
                if observation.sample.timestamp_s >= started:
                    screen = self.calibration.transform(observation.sample, observation.face)
                    self._record(period.label, observation, screen, CENTER)
        return {**asdict(period), "shown_s": shown_s, "end_s": self._clock()}

    # Trials

    def _run_trials(self, plans: Sequence[TrialPlan], note: str = "") -> None:
        for number, plan in enumerate(plans, start=1):
            stimulus = plan.stimulus
            lines = [
                f"Trial {number} of {len(plans)}: look at the point in the middle until it moves.",
                "Then follow it with your eyes only. Keep your head still all the time.",
                f"{stimulus.trajectory.value}, {stimulus.speed_name}, {plan.duration_s:.0f} seconds",
                "SPACE: start     ESC: quit",
            ]
            if note:
                lines.insert(2, note)
            calibration, place = self._correct_gaze(str(number), lines)
            self._run_trial(str(number), plan, calibration, place)

    def _run_trial(
        self, trial_id: str, plan: TrialPlan, calibration: ScreenCalibration, place: HeadPlace
    ) -> None:
        stimulus = plan.stimulus
        view = TrialView(
            target=(0.0, 0.0),
            simulated=self.feed.source != "webcam",
            show_feedback=self.config.get("realtime.show_feedback"),
            head_place=place,
            # Where the target does not pass: inside the circle and the rectangle, above the wave.
            panel_at=(0.5, 0.13 if stimulus.trajectory is TrajectoryType.SINUSOIDAL else 0.5),
        )
        state = MonitorState(view.indicator, "")
        monitor = None
        if self.models:
            monitor = WorkloadMonitor(self.models, self.config, self._clock)
            reference_s = max(plan.duration_s, self.config.get("stimulus.duration_s"))
            monitor.start_trial(stimulus.extent(reference_s), stimulus.speed_name)
            main_model = next(m for m in self.models if m.name == monitor.main_model)
            view.model, view.evidence = main_model.name, _evidence(main_model)
            state = MonitorState(view.indicator, "collecting data")
        onset_s = self.config.get("preprocessing.discard_onset_s")
        trail: deque[tuple[float, float]] = deque(maxlen=TRAIL_SAMPLES)
        track = TargetTrack()
        waiting: list[Observation] = []
        self._poll()  # samples from before the trial
        started = self._clock()

        def position(timestamp_s: float) -> FloatArray:
            return stimulus.position(max(0.0, timestamp_s - started))

        self.feed.look_at(position)
        last = started
        max_silence_s = self.config.get("realtime.max_gap_s")
        moved_since: float | None = None
        correction = ""
        while (now := self._clock()) - started < plan.duration_s:
            x, y = position(now)
            view.target = (float(x), float(y))
            view.trail = tuple(trail)
            view.preview = self.feed.preview
            view.fps, view.valid_share = self._camera_status()
            view.indicator, view.reason = state.indicator, state.reason
            if self._silence_s() > max_silence_s:
                # Without new samples the monitor would keep showing its last answer.
                view.indicator, view.reason = Indicator.UNCERTAIN, "no images from the camera"
                view.tracking, view.gaze = False, None
            view.head = None if self._face is None else average_place([self._face])
            if moved_since is not None and now - moved_since > max_silence_s:
                # Shown at once. The window of the monitor reports it with its next decision.
                view.indicator, view.head_correction = Indicator.UNCERTAIN, correction
            else:
                view.head_correction = ""
            draw_trial(self._canvas, view)
            self._show()
            track.add(now, *view.target)
            self.writer.write("stimulus", trial_id, now, *view.target)
            last = now

            waiting += self._poll()
            # A sample is only used once the target has been drawn before and after it.
            ready = [o for o in waiting if o.sample.timestamp_s <= track.last_time]
            waiting = waiting[len(ready) :]
            for observation in ready:
                sample = calibration.transform(observation.sample, observation.face)
                if sample.timestamp_s < started:
                    continue
                target = track.at(sample.timestamp_s)
                if observation.face is not None:
                    correction = find_head_correction(observation.face, place, self._head_limits)
                    if not correction:
                        moved_since = None
                    elif moved_since is None:
                        moved_since = sample.timestamp_s
                in_place = observation.face is None or not correction
                if monitor is not None and sample.timestamp_s >= started + onset_s:
                    state = monitor.update(sample, target, in_place)
                output_latency = self._clock() - sample.timestamp_s
                self.writer.write_sample(
                    trial_id,
                    observation.sample,
                    sample,
                    target,
                    observation.gaze_latency_s,
                    output_latency,
                    observation.face,
                )
                for decision in state.decisions:
                    self.writer.write_decision(trial_id, decision, state.indicator, output_latency)
                state = MonitorState(state.indicator, state.reason)
                view.tracking = sample.valid
                view.gaze = (sample.x, sample.y) if sample.valid else None
                if sample.valid:
                    trail.append((sample.x, sample.y))
        self.writer.write(
            "trials",
            trial_id,
            stimulus.trajectory.value,
            stimulus.speed_name,
            stimulus.speed_px_s,
            "" if plan.n_back is None else plan.n_back,
            started,
            last,
        )
        self.writer.save()


def _evidence(model: LiveModel) -> str:
    if model.validation is None:
        return "no evidence"
    return f"weak evidence: MCC {model.validation.mcc:.2f} in simulated webcam tests"
