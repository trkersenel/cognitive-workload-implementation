"""Measures how well the webcam application runs, from the files of a session."""

from __future__ import annotations

import resource
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from src.contracts import FloatArray
from src.eye_tracking.head_position import share_in_place
from src.recording import Session, read_face, read_head_rule
from src.synchronization import estimate_lag


@dataclass(frozen=True)
class RateSummary:
    """Regularity of a stream of events.

    Attributes:
        average_hz: Events per second.
        interval_p95_ms: 95% of the intervals are shorter.
        dropped: Events that should have come, judged by the median interval.
        dropped_share: The same as a share of all expected events.
    """

    average_hz: float
    interval_p95_ms: float
    dropped: int
    dropped_share: float


def summarize_rate(timestamps_s: Sequence[float] | FloatArray) -> RateSummary:
    """Summarize event times that belong to one uninterrupted stretch."""
    times = np.asarray(timestamps_s, dtype=np.float64)
    if len(times) < 3:
        raise ValueError("At least three events are needed")
    intervals = np.diff(times)
    # A frame that arrives late shortens the next interval, which counts as -1 and evens it out.
    dropped = max(0, int((np.round(intervals / np.median(intervals)) - 1).sum()))
    return RateSummary(
        average_hz=float(len(intervals) / intervals.sum()),
        interval_p95_ms=float(np.percentile(intervals, 95) * 1000),
        dropped=dropped,
        dropped_share=dropped / (len(times) + dropped),
    )


class ResourceMeter:
    """Measures processor time and memory of this process."""

    def __init__(self) -> None:
        self._wall = time.perf_counter()
        self._cpu = time.process_time()

    def read(self) -> dict[str, float]:
        """Return the values since the start. 100% means one processor core is busy."""
        wall = max(time.perf_counter() - self._wall, 1e-9)
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        divisor = 1024**2 if sys.platform == "darwin" else 1024  # bytes on macOS, KB on Linux
        return {
            "cpu_percent_of_one_core": 100 * (time.process_time() - self._cpu) / wall,
            "peak_memory_mb": peak / divisor,
        }


def summarize_latency(values_ms: Sequence[float] | FloatArray) -> dict[str, float]:
    """Return median, 95th percentile and maximum in milliseconds."""
    values = np.asarray(values_ms, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"median": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "median": float(np.median(values)),
        "p95": float(np.percentile(values, 95)),
        "max": float(values.max()),
    }


def summarize_session(session: Session) -> dict[str, Any]:
    """Compute the performance figures of all trials of a session."""
    trials = []
    for trial in session.trials.itertuples():
        samples = session.samples[session.samples["trial_id"] == trial.trial_id]
        drawn = session.stimulus[session.stimulus["trial_id"] == trial.trial_id]
        if len(samples) < 3 or len(drawn) < 3:
            continue
        gaze = samples[["gaze_x", "gaze_y"]].to_numpy(np.float64)
        target = samples[["target_x", "target_y"]].to_numpy(np.float64)
        times = samples["timestamp_s"].to_numpy(np.float64)
        distance = np.linalg.norm((gaze - target) * session.info["screen_mm"], axis=1)
        head = read_head_rule(session, trial.trial_id)
        trials.append(
            {
                "trial_id": trial.trial_id,
                "camera": vars(summarize_rate(times)),
                "display": vars(summarize_rate(drawn["timestamp_s"])),
                "tracking_available": float(samples["tracking_valid"].mean()),
                "head_in_place": float("nan")
                if head is None
                else share_in_place([f for f in map(read_face, samples.itertuples()) if f], *head),
                "median_distance_to_target_mm": float(np.nanmedian(distance)),
                "gaze_lag_s": estimate_lag(times, gaze, target),
            }
        )
    answered = session.predictions["level"].notna()
    return {
        "source": session.info["source"],
        "trials": trials,
        "gaze_latency_ms": summarize_latency(session.samples["gaze_latency_ms"]),
        "sample_to_output_ms": summarize_latency(session.samples["output_latency_ms"]),
        "inference_ms": summarize_latency(session.predictions["inference_ms"][answered]),
        "frame_to_prediction_ms": summarize_latency(session.predictions["output_latency_ms"]),
        "predictions_given": int(answered.sum()),
        "predictions_withheld": int((~answered).sum()),
        "resources": session.info.get("resources", {}),
    }


def format_summary(summary: dict[str, Any]) -> str:
    """Return the figures as readable text."""
    lines = [f"Source: {summary['source']}"]
    if summary["source"] == "simulated":
        lines.append("Simulated gaze. Camera, face detection and tracking quality are NOT measured.")
    for trial in summary["trials"]:
        camera, display = trial["camera"], trial["display"]
        lines += [
            f"Trial {trial['trial_id']}:",
            f"  camera            {camera['average_hz']:.1f} frames/s, "
            f"{camera['dropped']} dropped ({camera['dropped_share']:.1%})",
            f"  display           {display['average_hz']:.1f} images/s, "
            f"95% of intervals below {display['interval_p95_ms']:.0f} ms",
            f"  tracking          {trial['tracking_available']:.1%} of frames",
            f"  head in place     {trial['head_in_place']:.1%} of frames"
            if np.isfinite(trial["head_in_place"])
            else "  head in place     not checked",
            f"  gaze to target    {trial['median_distance_to_target_mm']:.0f} mm (median)",
            f"  gaze lag          {trial['gaze_lag_s']:.2f} s, including display and camera delay",
        ]
    names = {
        "gaze_latency_ms": "frame to gaze",
        "sample_to_output_ms": "frame to screen output",
        "inference_ms": "one model decision",
        "frame_to_prediction_ms": "frame to prediction",
    }
    for key, name in names.items():
        value = summary[key]
        measured = np.isfinite(value["median"])
        text = f"{value['median']:.1f} ms median, {value['p95']:.1f} ms p95" if measured else "none"
        lines.append(f"{name:<24}{text}")
    given, withheld = summary["predictions_given"], summary["predictions_withheld"]
    lines.append(f"{'model decisions':<24}{given} given, {withheld} withheld")
    for key, value in summary["resources"].items():
        lines.append(f"{key.replace('_', ' '):<24}{value:.0f}")
    return "\n".join(lines)
