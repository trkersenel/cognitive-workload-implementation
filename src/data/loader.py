"""Reads the dataset of Kosch et al. (2018) into ``Trial`` objects.

This is the only module that knows the raw file format. It was established by inspecting the files:

* ``p<id>/<trajectory>_<n-back>_<speed>.txt``: 6500 rows without a header, one row per sample at
  250 Hz. Fields are separated by tabs, in two files of participant 9 by commas. Field 1 is a
  timestamp in microseconds, fields 22 and 23 are the gaze position of the left eye in pixels.
  Fields 24 and 25 repeat the same values for the right eye.
* ``groundtruth/*.csv``: target position in pixels, one row per 4 ms from the start of the trial.
* The tracker writes (0, 0) when it loses the eyes. A few recordings end early and are padded.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from enum import Enum
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import Config
from src.contracts import (
    CoordinateSpace,
    FloatArray,
    GazeSegment,
    TargetSpeed,
    TrajectoryType,
    Trial,
)

logger = logging.getLogger(__name__)

TRAJECTORIES = {
    "c": (TrajectoryType.CIRCULAR, "Circle"),
    "r": (TrajectoryType.RECTANGULAR, "Rect"),
    "s": (TrajectoryType.SINUSOIDAL, "Sine"),
}
SPEEDS = {"s": (TargetSpeed.SLOW, "Slow"), "f": (TargetSpeed.FAST, "Fast")}
FILE_NAME = re.compile(r"([crs])_([0-3])_([sf])")
TIMESTAMP, LEFT_X, LEFT_Y, RIGHT_X, RIGHT_Y = 0, 21, 22, 23, 24


class DatasetError(ValueError):
    """The dataset is incomplete or a file does not have the expected format."""


class Clock(str, Enum):
    """How gaze samples are matched with the target.

    Some recordings skip samples. Matching by row then shifts the rest of the trial.
    """

    ROWS = "rows"
    TIMESTAMPS = "timestamps"


@dataclass(frozen=True, eq=False)
class Recording:
    """Raw content of one trial file. NaN marks missing values."""

    timestamps_us: FloatArray
    left_xy: FloatArray
    right_xy: FloatArray


def read_recording(path: Path) -> Recording:
    """Read one raw trial file."""
    with path.open(encoding="latin-1") as file:
        separator = "\t" if "\t" in file.readline() else ","
    columns = [TIMESTAMP, LEFT_X, LEFT_Y, RIGHT_X, RIGHT_Y]
    try:
        table = pd.read_csv(
            path,
            sep=separator,
            header=None,
            usecols=columns,
            encoding="latin-1",
            skip_blank_lines=False,
            low_memory=False,
        )
    except ValueError as error:
        raise DatasetError(f"{path}: {error}") from error
    values = table[columns].apply(pd.to_numeric, errors="coerce").to_numpy(np.float64)
    gaze = values[:, 1:]
    for eye in (gaze[:, :2], gaze[:, 2:]):
        eye[(eye == 0).all(axis=1) | np.isnan(eye).any(axis=1)] = np.nan
    return Recording(values[:, 0], gaze[:, :2], gaze[:, 2:])


def read_start(path: Path) -> float:
    """Return the timestamp of the first sample in microseconds, without reading the whole file."""
    with path.open(encoding="latin-1") as file:
        first = re.split(r"[\t,]", file.readline(), maxsplit=1)[0]
    try:
        return float(first)
    except ValueError as error:
        raise DatasetError(f"{path}: the first row has no timestamp") from error


def read_recording_order(raw_dir: Path, config: Config) -> pd.DataFrame:
    """Find out in which order the trials were recorded.

    A session is one person with one trajectory. The files do not name the order, but the clock of the
    tracker keeps running between the trials of a session.

    Returns:
        One row per trial with the columns participant, trajectory, speed, n_back and position. The first
        trial of a session has position 1.
    """
    rows = []
    for path in find_trial_files(raw_dir, config.get("dataset.excluded_participants")):
        trajectory, n_back, speed = path.stem.split("_")
        rows.append(
            {
                "participant": int(path.parent.name[1:]),
                "trajectory": TRAJECTORIES[trajectory][0].value,
                "speed": SPEEDS[speed][0].value,
                "n_back": int(n_back),
                "start_us": read_start(path),
            }
        )
    table = pd.DataFrame(rows)
    position = table.groupby(["participant", "trajectory"])["start_us"].rank(method="first")
    return table.drop(columns="start_us").assign(position=position.astype(int))


def read_target(raw_dir: Path, trajectory: str, speed: str) -> FloatArray:
    """Read the target path of one condition, shape (n, 2)."""
    name = f"{TRAJECTORIES[trajectory][1]}_Groundtruth_{SPEEDS[speed][1]}.csv"
    return np.loadtxt(raw_dir / "data" / "groundtruth" / name, delimiter=",")


def place_on_clock(
    recording: Recording, clock: Clock, n_samples: int, sampling_rate_hz: float
) -> FloatArray:
    """Return left-eye gaze at ``n_samples`` regular time steps. Gaps are NaN."""
    placed = np.full((n_samples, 2), np.nan)
    if clock is Clock.ROWS:
        count = min(n_samples, len(recording.left_xy))
        placed[:count] = recording.left_xy[:count]
        return placed
    timed = np.isfinite(recording.timestamps_us)
    if not timed.any():
        raise DatasetError("The recording has no timestamps")
    elapsed_s = (recording.timestamps_us[timed] - recording.timestamps_us[timed][0]) / 1e6
    index = np.round(elapsed_s * sampling_rate_hz).astype(int)
    inside = (index >= 0) & (index < n_samples)
    placed[index[inside]] = recording.left_xy[timed][inside]
    return placed


def _load_trial(
    path: Path, targets: dict[tuple[str, str], FloatArray], clock: Clock, sampling_rate_hz: float
) -> Trial:
    match = FILE_NAME.fullmatch(path.stem)
    if match is None:
        raise DatasetError(f"Unexpected file name: {path}")
    trajectory, n_back, speed = match.groups()
    recording = read_recording(path)
    n_samples = len(recording.left_xy)
    target_xy = targets[trajectory, speed]
    if len(target_xy) < n_samples:
        raise DatasetError(f"{path}: {n_samples} samples but only {len(target_xy)} target rows")
    return Trial(
        participant_id=int(path.parent.name.removeprefix("p")),
        trajectory=TRAJECTORIES[trajectory][0],
        speed=SPEEDS[speed][0],
        n_back=int(n_back),
        gaze=GazeSegment(
            np.arange(n_samples) / sampling_rate_hz,
            place_on_clock(recording, clock, n_samples, sampling_rate_hz),
            CoordinateSpace.SCREEN_PX,
        ),
        target_xy=target_xy[:n_samples],
    )


def find_trial_files(raw_dir: Path, excluded: Iterable[int] = ()) -> list[Path]:
    """List trial files by participant, without the excluded ones."""
    skipped = {f"p{participant}" for participant in excluded}
    files = [f for f in (raw_dir / "data").glob("p*/*.txt") if f.parent.name not in skipped]
    if not files:
        raise FileNotFoundError(
            f"No trials in {raw_dir}. Run: python3.13 -m src.main download"
        )
    return sorted(files, key=lambda f: (int(f.parent.name[1:]), f.stem))


def load_dataset(
    raw_dir: Path, config: Config, clock: Clock, *, include_excluded: bool = False
) -> list[Trial]:
    """Load every usable trial.

    Args:
        raw_dir: Dataset folder created by the ``download`` command.
        config: Uses ``dataset.*``.
        clock: How samples are matched with the target.
        include_excluded: Also load the participants the paper excludes.

    Returns:
        Trials in screen pixels, sorted by participant. The paper's exclusions leave 357.

    Raises:
        FileNotFoundError: If ``raw_dir`` has no dataset files.
        DatasetError: If a file is malformed or trials are missing.
    """
    excluded = () if include_excluded else config.get("dataset.excluded_participants")
    files = find_trial_files(raw_dir, excluded)
    targets = {(t, s): read_target(raw_dir, t, s) for t in TRAJECTORIES for s in SPEEDS}
    load = partial(
        _load_trial,
        targets=targets,
        clock=clock,
        sampling_rate_hz=config.get("dataset.sampling_rate_hz"),
    )
    with ThreadPoolExecutor(4) as pool:
        trials = list(pool.map(load, files))
    expected = config.get("dataset.expected_trials")
    if not include_excluded and len(trials) != expected:
        raise DatasetError(f"Expected {expected} trials, found {len(trials)}")
    logger.info("Loaded %d trials, matched by %s", len(trials), clock.value)
    return trials


def _describe(path: Path, sampling_rate_hz: float) -> dict[str, object]:
    recording = read_recording(path)
    lost = np.isnan(recording.left_xy).any(axis=1)
    seen = np.flatnonzero(~lost)
    timed = recording.timestamps_us[np.isfinite(recording.timestamps_us)]
    steps_s = np.diff(timed) / 1e6
    gaps_s = steps_s[steps_s > 2 / sampling_rate_hz] - 1 / sampling_rate_hz
    both = ~lost & ~np.isnan(recording.right_xy).any(axis=1)
    trajectory, n_back, speed = path.stem.split("_")
    trailing = len(lost) - 1 - seen[-1] if len(seen) else len(lost)
    return {
        "participant": int(path.parent.name[1:]),
        "trajectory": TRAJECTORIES[trajectory][0].value,
        "speed": SPEEDS[speed][0].value,
        "n_back": int(n_back),
        "rows": len(lost),
        "rows_without_timestamp": int(np.isnan(recording.timestamps_us).sum()),
        "timestamps_ordered": bool((steps_s > 0).all()),
        "lost_share": float(lost.mean()),
        "trailing_loss_s": float(trailing / sampling_rate_hz),
        "skipped_time_s": float(gaps_s.sum()),
        "eyes_identical": bool(
            np.array_equal(recording.left_xy[both], recording.right_xy[both])
        ),
    }


def build_dataset_report(raw_dir: Path, config: Config, trials: Sequence[Trial]) -> pd.DataFrame:
    """Describe the quality of every raw file, including the excluded participants.

    Args:
        raw_dir: Dataset folder.
        config: Uses ``dataset.*``.
        trials: All trials matched by timestamps, in file order, for the distance to the target.
    """
    files = find_trial_files(raw_dir)
    describe = partial(_describe, sampling_rate_hz=config.get("dataset.sampling_rate_hz"))
    with ThreadPoolExecutor(4) as pool:
        report = pd.DataFrame(pool.map(describe, files))
    report["median_distance_px"] = [
        float(np.nanmedian(np.linalg.norm(t.gaze.xy - t.target_xy, axis=1))) for t in trials
    ]
    report["excluded"] = report["participant"].isin(config.get("dataset.excluded_participants"))
    return report
