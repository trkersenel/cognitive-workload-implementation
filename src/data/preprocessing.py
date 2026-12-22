"""Preprocessing steps: trimming, lost samples, normalization, resampling, sliding windows.

Nothing here is learned from participants, so no step can leak information between folds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np

from src.config import Config
from src.contracts import FloatArray, GazeSegment, Trial
from src.data.loader import Clock
from src.features.gaze_features import moving_average


class MissingSamples(str, Enum):
    """What replaces samples the tracker lost."""

    ZERO = "zero"  # (0, 0), exactly as recorded
    INTERPOLATE = "interpolate"  # linear between neighbours, constant at the ends


@dataclass(frozen=True)
class Variant:
    """One way of preparing the dataset, defined under ``variants`` in the configuration."""

    name: str
    clock: Clock
    missing_samples: MissingSamples
    discard_onset_s: float
    discard_ending_s: float


def read_variant(name: str, config: Config) -> Variant:
    """Read a dataset variant from the configuration."""
    key = f"variants.{name}"
    return Variant(
        name=name,
        clock=Clock(config.get(f"{key}.clock")),
        missing_samples=MissingSamples(config.get(f"{key}.missing_samples")),
        discard_onset_s=config.get("preprocessing.discard_onset_s"),
        discard_ending_s=config.get(f"{key}.discard_ending_s"),
    )


def trim(trial: Trial, onset_s: float, ending_s: float) -> Trial:
    """Remove the start of a trial, when the eyes search the target, and optionally the end."""
    times = trial.gaze.timestamps_s
    step = times[1] - times[0]
    # Half a step of tolerance keeps rounding errors from adding or dropping a sample.
    keep = (times >= times[0] + onset_s - step / 2) & (times <= times[-1] - ending_s + step / 2)
    if keep.sum() < 2:
        raise ValueError(f"Nothing is left after removing {onset_s} s and {ending_s} s")
    gaze = GazeSegment(times[keep], trial.gaze.xy[keep], trial.gaze.space)
    return replace(trial, gaze=gaze, target_xy=trial.target_xy[keep])


def fill_missing(gaze: GazeSegment, method: MissingSamples) -> GazeSegment:
    """Replace lost samples, so that the result contains no NaN."""
    lost = np.isnan(gaze.xy).any(axis=1)
    if not lost.any():
        return gaze
    if lost.all():
        raise ValueError("The tracker lost the eyes during the whole recording")
    xy = gaze.xy.copy()
    if method is MissingSamples.ZERO:
        xy[lost] = 0.0
    else:
        for axis in range(2):
            xy[lost, axis] = np.interp(
                gaze.timestamps_s[lost], gaze.timestamps_s[~lost], xy[~lost, axis]
            )
    return GazeSegment(gaze.timestamps_s, xy, gaze.space)


def minmax_normalize(xy: FloatArray, reference_xy: FloatArray) -> FloatArray:
    """Scale a path of shape (n, 2) with the per-axis minimum and maximum of a reference path.

    With the target as reference, target and gaze share the same scale and gaze may fall outside
    [0, 1]. The target is the stimulus, not participant data, so nothing is learned from a person.
    """
    low, high = reference_xy.min(axis=0), reference_xy.max(axis=0)
    if np.any(high <= low):
        raise ValueError("The reference path must extend along both axes")
    return (xy - low) / (high - low)


def preprocess(trials: Sequence[Trial], variant: Variant) -> list[Trial]:
    """Trim every trial and replace lost samples. Identifiers and labels are kept.

    Normalization is not done here, because it differs between models.
    """
    trimmed = [trim(t, variant.discard_onset_s, variant.discard_ending_s) for t in trials]
    return [replace(t, gaze=fill_missing(t.gaze, variant.missing_samples)) for t in trimmed]


def resample(trial: Trial, rate_hz: float) -> Trial:
    """Read a trial at another sampling rate, linearly interpolated between its samples.

    Used to see the 250 Hz recordings as a 30 Hz camera would. Values are not averaged first,
    because a camera frame is also close to a single moment. The trial must not contain NaN.
    """
    times = trial.gaze.timestamps_s
    count = int(np.floor((times[-1] - times[0]) * rate_hz + 1e-6)) + 1
    new_times = times[0] + np.arange(count) / rate_hz

    def read(path: FloatArray) -> FloatArray:
        return np.column_stack([np.interp(new_times, times, path[:, axis]) for axis in range(2)])

    gaze = GazeSegment(new_times, read(trial.gaze.xy), trial.gaze.space)
    return replace(trial, gaze=gaze, target_xy=read(trial.target_xy))


def smooth_gaze(gaze: GazeSegment, frames: int) -> GazeSegment:
    """Average each sample with the ``frames - 1`` samples before it, like gazetimation does."""
    if frames <= 1:
        return gaze
    xy = np.column_stack([moving_average(gaze.xy[:, axis], frames) for axis in range(2)])
    return GazeSegment(gaze.timestamps_s, xy, gaze.space)


def sliding_windows(trial: Trial, window_s: float, step_s: float) -> list[Trial]:
    """Cut a trial into overlapping windows of ``window_s`` that start every ``step_s``."""
    if window_s <= 0 or step_s <= 0:
        raise ValueError("window_s and step_s must be positive")
    times = trial.gaze.timestamps_s - trial.gaze.timestamps_s[0]
    sample_s = float(np.median(np.diff(times)))
    windows = []
    start = 0.0
    while start + window_s <= times[-1] + 1.5 * sample_s:
        first, last = np.searchsorted(times, [start - sample_s / 2, start + window_s - sample_s / 2])
        gaze = GazeSegment(
            trial.gaze.timestamps_s[first:last], trial.gaze.xy[first:last], trial.gaze.space
        )
        windows.append(replace(trial, gaze=gaze, target_xy=trial.target_xy[first:last]))
        start += step_s
    return windows
