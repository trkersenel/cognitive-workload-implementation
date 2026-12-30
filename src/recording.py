"""Saves sessions as text files, and reads and replays them.

A session is a folder with

* ``session.json``: source, configuration, calibration, models, screen, camera and performance,
* ``trials.csv``: one row per trial with target, speed, start and end, empty after a speech check,
* ``samples.csv``: one row per camera frame with gaze, target, validity, latency, head pose, eight points of
  the face and the opening of the mouth,
* ``stimulus.csv``: one row per target position drawn on the screen,
* ``predictions.csv``: one row per model decision.

Gaze is personal data, so the folder is not part of the repository. Raw video is only saved if
``webcam.record_video`` is switched on.
"""

from __future__ import annotations

import csv
import json
from dataclasses import astuple, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config
from src.contracts import (
    FACE_POINTS,
    CoordinateSpace,
    FaceMeasurement,
    GazeSample,
    GazeSegment,
    TargetSpeed,
    Trial,
)
from src.evaluation.live_models import load_live_models
from src.eye_tracking.head_position import (
    HeadLimits,
    HeadPlace,
    find_head_correction,
    is_measured,
)
from src.realtime import Decision, Indicator, WorkloadMonitor
from src.stimulus import Stimulus, create_stimulus

POINT_COLUMNS = tuple(f"{name}_{axis}" for name in FACE_POINTS for axis in ("x", "y"))
COLUMNS = {
    "trials": ("trial_id", "trajectory", "speed", "speed_px_s", "n_back", "start_s", "end_s"),
    "samples": (
        "trial_id",
        "frame_id",
        "timestamp_s",
        "camera_x",
        "camera_y",
        "gaze_x",
        "gaze_y",
        "target_x",
        "target_y",
        "tracking_valid",
        "confidence",
        "gaze_latency_ms",
        "output_latency_ms",
        "head_yaw",
        "head_pitch",
        "head_roll",
        "head_x",
        "head_y",
        "head_z",
        "eye_x",
        "eye_y",
        "arrow_x",
        "arrow_y",
        "mouth_open",
        *POINT_COLUMNS,
    ),
    "stimulus": ("trial_id", "timestamp_s", "target_x", "target_y"),
    "predictions": (
        "trial_id",
        "timestamp_s",
        "model",
        "level",
        "score",
        "reason",
        "indicator",
        "inference_ms",
        "output_latency_ms",
    ),
}
FACE_COLUMNS = COLUMNS["samples"][COLUMNS["samples"].index("head_yaw") :]
# Columns are only ever added at the end. Older recordings stop at one of these.
OLDER_SAMPLE_COLUMNS = tuple(
    COLUMNS["samples"][: COLUMNS["samples"].index(last) + 1]
    for last in ("output_latency_ms", "arrow_y")
)
# Trial ids of samples outside a trial. The point shown before trial 2 has the id "correction-2".
CALIBRATION, VALIDATION, CORRECTION = "calibration", "validation", "correction"
AFTERWARDS = "afterwards"  # the points of the validation again, after the trials of a gaze check


def correction_label(trial_id: str) -> str:
    """Return the trial id for the samples of the point before a trial."""
    return f"{CORRECTION}-{trial_id}"


class SessionError(ValueError):
    """A session folder is incomplete or damaged."""


class SessionWriter:
    """Writes one session. Use it in a ``with`` block, so that files are closed after an error."""

    def __init__(self, parent: Path, now: datetime | None = None) -> None:
        name = (now or datetime.now()).strftime("%Y-%m-%d_%H-%M-%S")
        self.folder = parent / name
        self.folder.mkdir(parents=True, exist_ok=False)
        self.info: dict[str, Any] = {"session_id": name}
        self._files = {
            key: (self.folder / f"{key}.csv").open("w", newline="", encoding="utf-8")
            for key in COLUMNS
        }
        self._writers = {key: csv.writer(file) for key, file in self._files.items()}
        for key, columns in COLUMNS.items():
            self._writers[key].writerow(columns)

    def __enter__(self) -> SessionWriter:
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self.save()
        for file in self._files.values():
            file.close()

    def save(self) -> None:
        """Write everything to disk, so that a crash later in the session cannot lose it."""
        for file in self._files.values():
            file.flush()
        content = json.dumps(self.info, indent=2, default=_plain)
        (self.folder / "session.json").write_text(content, encoding="utf-8")

    def write(self, table: str, *values: Any) -> None:
        """Append one row. Floats keep all digits, so that a replay gives identical results."""
        if len(values) != len(COLUMNS[table]):
            raise ValueError(f"{table} needs {len(COLUMNS[table])} values, got {len(values)}")
        self._writers[table].writerow(values)

    def write_sample(
        self,
        trial_id: str,
        camera: GazeSample,
        screen: GazeSample | None,
        target: tuple[float, float],
        gaze_latency_s: float,
        output_latency_s: float,
        face: FaceMeasurement | None = None,
    ) -> None:
        """Append a camera frame. ``screen`` is None before the calibration exists."""
        gaze = (np.nan, np.nan) if screen is None else (screen.x, screen.y)
        self.write(
            "samples",
            trial_id,
            camera.frame_id,
            camera.timestamp_s,
            camera.x,
            camera.y,
            *gaze,
            *target,
            int(camera.valid),
            camera.confidence,
            gaze_latency_s * 1000,
            output_latency_s * 1000,
            *_face_values(face),
        )

    def write_decision(
        self, trial_id: str, decision: Decision, indicator: Indicator, output_latency_s: float
    ) -> None:
        """Append a model decision."""
        self.write(
            "predictions",
            trial_id,
            decision.timestamp_s,
            decision.model,
            "" if decision.level is None else decision.level.name.lower(),
            decision.score,
            decision.reason,
            indicator.name.lower(),
            decision.inference_ms,
            output_latency_s * 1000,
        )


def _face_values(face: FaceMeasurement | None) -> list[float]:
    if face is None:
        return [np.nan] * len(FACE_COLUMNS)
    *values, points = astuple(face)
    return [*values, *points]


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot save {type(value).__name__}")


@dataclass(frozen=True, eq=False)
class Session:
    """A recorded session."""

    folder: Path
    info: dict[str, Any]
    trials: pd.DataFrame
    samples: pd.DataFrame
    stimulus: pd.DataFrame
    predictions: pd.DataFrame


def read_session(folder: Path) -> Session:
    """Read a session folder and check that it is complete."""
    tables = {}
    try:
        info = json.loads((folder / "session.json").read_text(encoding="utf-8"))
        for name, columns in COLUMNS.items():
            table = pd.read_csv(
                folder / f"{name}.csv",
                dtype={"trial_id": str, "reason": str, "level": str, "speed": str},
                keep_default_na=True,
                float_precision="round_trip",
            )
            if name == "samples" and tuple(table.columns) in OLDER_SAMPLE_COLUMNS:
                table = table.reindex(columns=columns)
            if tuple(table.columns) != columns:
                raise SessionError(f"{folder / name}.csv has unexpected columns")
            tables[name] = table
    except FileNotFoundError as error:
        raise SessionError(f"Incomplete session: {error.filename} is missing") from error
    except json.JSONDecodeError as error:
        raise SessionError(f"{folder}/session.json is damaged") from error
    return Session(folder, info, **tables)


def _stimulus_of(row: Any, config: Config) -> Stimulus:
    known = row.speed in [speed.value for speed in TargetSpeed]
    return create_stimulus(config, row.trajectory, row.speed if known else row.speed_px_s)


def session_config(session: Session) -> Config:
    """Return the configuration the session was recorded with."""
    return Config(session.info["config"])


def read_face(row: Any) -> FaceMeasurement | None:
    """Return the face behind a row of ``samples.csv``, or None if there was none."""
    values = [float(getattr(row, column)) for column in FACE_COLUMNS]
    single = len(values) - len(POINT_COLUMNS)
    face = FaceMeasurement(*values[:single], tuple(values[single:]))
    return face if is_measured(face) else None


def read_head_rule(session: Session, trial_id: str) -> tuple[HeadPlace, HeadLimits] | None:
    """Return where the head had to be during a trial, or None for sessions that did not check it.

    This is the position at the point before the trial. Older sessions have no such point and used the
    position of the calibration.
    """
    correction = session.info.get("corrections", {}).get(trial_id)
    place = (correction or session.info.get("calibration", {})).get("head")
    if place is None:
        return None
    limits = session_config(session).get("calibration.head_limits")
    return HeadPlace(**place), HeadLimits(**limits)


def replay(session: Session, live_models: Path) -> pd.DataFrame:
    """Send the recorded gaze through the models again.

    Returns:
        The decisions in the format of ``predictions.csv``, without the timing columns.
    """
    if not session.info.get("models"):
        raise SessionError(f"{session.folder} was recorded without workload models")
    config = session_config(session)
    calibration = session.info["calibration"]
    objection = calibration.get("objection", "")
    models = load_live_models(live_models, config, calibration["sample_noise"], objection)
    monitor = WorkloadMonitor(models, config)
    onset_s = config.get("preprocessing.discard_onset_s")
    rows = []
    for trial in session.trials.itertuples():
        stimulus = _stimulus_of(trial, config)
        monitor.start_trial(stimulus.extent(config.get("stimulus.duration_s")), stimulus.speed_name)
        head = read_head_rule(session, trial.trial_id)
        for row in session.samples[session.samples["trial_id"] == trial.trial_id].itertuples():
            if row.timestamp_s < trial.start_s + onset_s:
                continue
            sample = GazeSample(
                row.frame_id,
                row.timestamp_s,
                row.gaze_x,
                row.gaze_y,
                CoordinateSpace.NORMALIZED,
                row.confidence,
                bool(row.tracking_valid),
            )
            face = read_face(row)
            moved = head is not None and face is not None and find_head_correction(face, *head)
            state = monitor.update(sample, (row.target_x, row.target_y), not moved)
            for decision in state.decisions:
                level = None if decision.level is None else decision.level.name.lower()
                rows.append(
                    (
                        trial.trial_id,
                        decision.timestamp_s,
                        decision.model,
                        level,
                        decision.score,
                        decision.reason or None,
                        state.indicator.name.lower(),
                    )
                )
    return pd.DataFrame(rows, columns=COLUMNS["predictions"][:7])


def count_differences(recorded: pd.DataFrame, replayed: pd.DataFrame) -> int:
    """Count decisions that differ between a recording and its replay."""
    if len(recorded) != len(replayed):
        return max(len(recorded), len(replayed))
    columns = ["trial_id", "model", "level", "reason", "indicator"]
    same = pd.Series(True, index=range(len(recorded)))
    for column in columns:
        first, second = recorded[column].reset_index(drop=True), replayed[column]
        same &= (first == second) | (first.isna() & second.isna())
    same &= np.isclose(recorded["score"], replayed["score"], rtol=1e-9, equal_nan=True)
    return int((~same).sum())


def to_trials(session: Session, participant_id: int = 0) -> list[Trial]:
    """Convert labelled trials to the format of the offline experiments.

    Only trials with an n-back level stated by the experimenter are returned. A label is never derived
    from a prediction.
    """
    config = session_config(session)
    screen = np.array(config.get("dataset.screen_size_px"), dtype=np.float64)
    trials = []
    for row in session.trials.itertuples():
        if pd.isna(row.n_back) or row.speed not in [speed.value for speed in TargetSpeed]:
            continue
        samples = session.samples[session.samples["trial_id"] == row.trial_id]
        samples = samples.dropna(subset=["target_x", "target_y"])
        gaze = GazeSegment(
            samples["timestamp_s"].to_numpy(np.float64),
            samples[["gaze_x", "gaze_y"]].to_numpy(np.float64) * screen,
            CoordinateSpace.SCREEN_PX,
        )
        trials.append(
            Trial(
                participant_id,
                _stimulus_of(row, config).trajectory,
                TargetSpeed(row.speed),
                int(row.n_back),
                gaze,
                samples[["target_x", "target_y"]].to_numpy(np.float64) * screen,
            )
        )
    return trials
