"""Matches gaze samples with the target position shown at the same moment.

The camera and the display run at different rates. Both are stamped with the same monotonic clock, and
the target is read at the time of each camera frame.
"""

from __future__ import annotations

import numpy as np

from src.contracts import FloatArray


class TargetTrack:
    """The target positions that were really drawn, with their times.

    Args:
        max_gap_s: If the display stood still for longer, the target position in between is unknown.
    """

    def __init__(self, max_gap_s: float = 0.1) -> None:
        self.max_gap_s = max_gap_s
        self._times: list[float] = []
        self._xy: list[tuple[float, float]] = []

    def __len__(self) -> int:
        return len(self._times)

    @property
    def last_time(self) -> float:
        """Time of the latest drawn position, or minus infinity."""
        return self._times[-1] if self._times else -np.inf

    def add(self, timestamp_s: float, x: float, y: float) -> None:
        """Record a drawn position. Times must increase."""
        if timestamp_s <= self.last_time:
            raise ValueError("Target times must be strictly increasing")
        self._times.append(timestamp_s)
        self._xy.append((x, y))

    def at(self, timestamp_s: float) -> tuple[float, float]:
        """Return the target position at a moment, interpolated between two drawn positions.

        Returns NaN if the target was not shown then. Positions are never extrapolated.
        """
        after = int(np.searchsorted(self._times, timestamp_s))
        if after < len(self._times) and self._times[after] == timestamp_s:
            return self._xy[after]
        if after == 0 or after == len(self._times):
            return np.nan, np.nan
        start, end = self._times[after - 1], self._times[after]
        if end - start > self.max_gap_s:
            return np.nan, np.nan
        share = (timestamp_s - start) / (end - start)
        (x0, y0), (x1, y1) = self._xy[after - 1], self._xy[after]
        return x0 + share * (x1 - x0), y0 + share * (y1 - y0)

    def to_arrays(self) -> tuple[FloatArray, FloatArray]:
        """Return times (n,) and positions (n, 2)."""
        return np.array(self._times), np.array(self._xy, dtype=np.float64).reshape(-1, 2)


def estimate_lag(
    timestamps_s: FloatArray, gaze_xy: FloatArray, target_xy: FloatArray, max_lag_s: float = 0.6
) -> float:
    """Return by how many seconds the gaze follows the target, or NaN if it does not follow it.

    The lag contains the reaction of the eyes and the unknown delays of display and camera, so it can
    only be reported, not split up. It is the shift with the highest correlation of both axes.
    """
    usable = np.isfinite(gaze_xy).all(axis=1) & np.isfinite(target_xy).all(axis=1)
    if usable.sum() < 30:
        return float("nan")
    times, gaze = timestamps_s[usable], gaze_xy[usable]
    target_ok = np.isfinite(target_xy).all(axis=1)
    lags = np.arange(-0.1, max_lag_s + 1e-9, 0.01)
    scores = []
    for lag in lags:
        inside = (times - lag >= timestamps_s[target_ok][0]) & (times - lag <= times[-1])
        shifted = np.column_stack(
            [
                np.interp(times[inside] - lag, timestamps_s[target_ok], target_xy[target_ok, axis])
                for axis in range(2)
            ]
        )
        centered_gaze = gaze[inside] - gaze[inside].mean(axis=0)
        centered_target = shifted - shifted.mean(axis=0)
        scale = np.sqrt((centered_gaze**2).sum(axis=0) * (centered_target**2).sum(axis=0))
        moving = scale > 1e-12
        products = (centered_gaze * centered_target).sum(axis=0)
        scores.append(float(np.mean(products[moving] / scale[moving])) if moving.any() else 0.0)
    best = int(np.argmax(scores))
    return float(lags[best]) if scores[best] > 0.5 else float("nan")
