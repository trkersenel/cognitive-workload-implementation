"""Real-time logic: sliding window, classification, majority vote.

It consumes gaze samples from any source, so it can be tested with recorded or simulated data and has no
dependency on a camera or a display.
"""

from __future__ import annotations

import time
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from src.config import Config
from src.contracts import CoordinateSpace, FloatArray, GazeSample, GazeSegment, WorkloadLevel
from src.evaluation.live_models import LiveModel, extract_window_features


class Indicator(str, Enum):
    """State shown to the user, with the paper's colors."""

    LOW = "green"
    HIGH = "red"
    UNCERTAIN = "gray"


@dataclass(frozen=True)
class Decision:
    """Answer of one model for one window. ``level`` is None when ``reason`` prevents an answer."""

    timestamp_s: float
    model: str
    level: WorkloadLevel | None
    score: float
    reason: str
    inference_ms: float


@dataclass(frozen=True)
class MonitorState:
    """What the application shows. ``decisions`` holds new decisions only."""

    indicator: Indicator
    reason: str
    decisions: tuple[Decision, ...] = ()


def majority_vote(levels: Sequence[WorkloadLevel]) -> WorkloadLevel | None:
    """Return the most frequent of the recent decisions, or None for a tie or no decision."""
    high = sum(level is WorkloadLevel.HIGH for level in levels)
    low = len(levels) - high
    if high == low:
        return None
    return WorkloadLevel.HIGH if high > low else WorkloadLevel.LOW


class SampleWindow:
    """The most recent gaze samples together with the target shown at the same moments.

    Args:
        window_s: Length of the window.
        rate_hz: Expected rate of the samples.
        min_valid_share: Smallest share of the window that valid samples must cover.
        max_gap_s: Longest stretch without a valid sample.
    """

    def __init__(
        self, window_s: float, rate_hz: float, min_valid_share: float, max_gap_s: float
    ) -> None:
        self.window_s = window_s
        self.rate_hz = rate_hz
        self.min_valid_share = min_valid_share
        self.max_gap_s = max_gap_s
        self._rows: deque[tuple[float, float, float, float, float, bool, bool]] = deque()

    def add(
        self, sample: GazeSample, target: tuple[float, float], head_in_place: bool = True
    ) -> None:
        """Add a calibrated sample. Samples must arrive in order.

        A sample recorded with the head out of place counts as lost, because the calibration does not
        hold for it.
        """
        if sample.space is not CoordinateSpace.NORMALIZED:
            raise ValueError("Calibrate the gaze before it enters the window")
        if self._rows and sample.timestamp_s <= self._rows[-1][0]:
            raise ValueError("Samples must have increasing timestamps")
        usable = sample.valid and head_in_place
        self._rows.append(
            (sample.timestamp_s, sample.x, sample.y, *target, usable, not head_in_place)
        )
        oldest = sample.timestamp_s - self.window_s - 1.0  # one spare second for interpolation
        while self._rows[0][0] < oldest:
            self._rows.popleft()

    @property
    def span_s(self) -> float:
        """Time covered by the stored samples."""
        return self._rows[-1][0] - self._rows[0][0] if self._rows else 0.0

    def read(self) -> tuple[GazeSegment, FloatArray] | str:
        """Return gaze and target of the window, or the reason why the window is not usable.

        Samples keep their own times. Moving them to an even grid would average neighbouring samples and
        make the gaze look smoother than it is. Only lost samples, such as blinks, are interpolated, as
        in the training data.
        """
        if self.span_s < self.window_s - 1.5 / self.rate_hz:
            return "collecting data"
        rows = np.array(self._rows, dtype=np.float64)
        rows = rows[rows[:, 0] > rows[-1, 0] - self.window_s + 0.5 / self.rate_hz]
        times = rows[:, 0]
        valid = rows[:, 5] == 1
        moved = rows[:, 6].any()
        gaps = np.diff(np.concatenate([[times[0]], times[valid], [times[-1]]]))
        if gaps.max() > self.max_gap_s:
            return "head moved, collecting new data" if moved else "eyes lost for too long"
        # Gaps up to one and a half frames are normal.
        missing = np.maximum(gaps - 1.5 / self.rate_hz, 0).sum()
        if 1 - missing / self.window_s < self.min_valid_share:
            return "head moved, collecting new data" if moved else "too many lost samples"
        gaze = np.column_stack(
            [np.interp(times, times[valid], rows[valid, column]) for column in (1, 2)]
        )
        return GazeSegment(times, gaze, CoordinateSpace.NORMALIZED), rows[:, 3:5]


class WorkloadMonitor:
    """Turns a stream of gaze samples into a stable workload estimate.

    All given models are evaluated. The one named by ``realtime.estimator`` controls the indicator.

    Args:
        models: Models from ``load_live_models``, including those that cannot be used.
        config: Project configuration.
        clock: Measures the inference time.
    """

    def __init__(
        self,
        models: Sequence[LiveModel],
        config: Config,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.models = tuple(models)
        self.main_model = config.get("realtime.estimator")
        if self.main_model not in [model.name for model in models]:
            raise ValueError(f"Unknown estimator '{self.main_model}' in realtime.estimator")
        self._config = config
        self._clock = clock
        self._screen = np.array(config.get("dataset.screen_size_px"), dtype=np.float64)
        self._smoothing = config.get("realtime.smoothing_frames")
        self._step_s = config.get("realtime.step_s")
        self._votes: deque[WorkloadLevel] = deque(maxlen=config.get("realtime.vote_length"))
        self.start_trial(None, None)

    def start_trial(self, scale_xy: FloatArray | None, speed_name: str | None) -> None:
        """Forget all samples and votes.

        Args:
            scale_xy: Corners of the target's path as screen fractions, or None without a target.
            speed_name: ``slow``, ``fast`` or ``custom``. The models only know slow targets.
        """
        self._window = SampleWindow(
            *(
                self._config.get(f"realtime.{key}")
                for key in ("window_s", "rate_hz", "min_valid_share", "max_gap_s")
            )
        )
        self._votes.clear()
        self._scale = None if scale_xy is None else scale_xy * self._screen
        self._trained_for_speed = speed_name == "slow"
        self._next_decision_s = -np.inf
        self._state = MonitorState(Indicator.UNCERTAIN, "collecting data")

    def update(
        self, sample: GazeSample, target: tuple[float, float], head_in_place: bool = True
    ) -> MonitorState:
        """Add a calibrated sample and the target shown at its time, and return the current state."""
        self._window.add(sample, target, head_in_place)
        if sample.timestamp_s < self._next_decision_s:
            return MonitorState(self._state.indicator, self._state.reason)
        window = self._window.read()
        if window == "collecting data":
            return self._state
        self._next_decision_s = sample.timestamp_s + self._step_s - 0.5 / self._window.rate_hz
        decisions = tuple(self._decide(model, window, sample.timestamp_s) for model in self.models)
        main = next(d for d in decisions if d.model == self.main_model)
        if main.level is None:
            self._votes.clear()
            self._state = MonitorState(Indicator.UNCERTAIN, main.reason, decisions)
            return self._state
        self._votes.append(main.level)
        winner = majority_vote(self._votes)
        if winner is None:
            self._state = MonitorState(Indicator.UNCERTAIN, "decisions are split", decisions)
        else:
            self._state = MonitorState(Indicator[winner.name], "", decisions)
        return self._state

    def _decide(
        self, model: LiveModel, window: tuple[GazeSegment, FloatArray] | str, timestamp_s: float
    ) -> Decision:
        started = self._clock()

        def answer(level: WorkloadLevel | None, score: float, reason: str) -> Decision:
            elapsed_ms = (self._clock() - started) * 1000
            return Decision(timestamp_s, model.name, level, score, reason, elapsed_ms)

        if model.estimator is None:
            return answer(None, np.nan, model.reason)
        if not self._trained_for_speed:
            return answer(None, np.nan, "only trained on the slow targets of the dataset")
        if isinstance(window, str):
            return answer(None, np.nan, window)
        gaze, target = window
        target_known = bool(np.isfinite(target).all())
        if model.estimator.requires_target and not target_known:
            return answer(None, np.nan, "target position unknown")
        if model.estimator.needs_even_sampling:
            gaze, target = self._even_grid(gaze, target)
        features = extract_window_features(
            model.estimator,
            GazeSegment(gaze.timestamps_s, gaze.xy * self._screen, CoordinateSpace.SCREEN_PX),
            target * self._screen if target_known else None,
            self._scale,
            self._smoothing,
        )
        if not model.covers(features):
            return answer(None, np.nan, "gaze unlike anything in the training data")
        estimate = model.estimator.predict_features(features)
        return answer(estimate.level, estimate.score, "")

    def _even_grid(
        self, gaze: GazeSegment, target: FloatArray
    ) -> tuple[GazeSegment, FloatArray]:
        """Read a window at the number of evenly spaced times used in training."""
        rate_hz = self._window.rate_hz
        count = round(self._window.window_s * rate_hz)
        times = gaze.timestamps_s[-1] - np.arange(count - 1, -1, -1) / rate_hz

        def read(path: FloatArray) -> FloatArray:
            return np.column_stack(
                [np.interp(times, gaze.timestamps_s, path[:, axis]) for axis in range(2)]
            )

        return GazeSegment(times, read(gaze.xy), gaze.space), read(target)
