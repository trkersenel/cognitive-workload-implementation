"""Camera access. Knows nothing about gaze or workload."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class Frame:
    """One camera image (height, width, 3) with its capture time."""

    timestamp_s: float
    image: NDArray[np.uint8]


class Webcam:
    """Camera that is released when the ``with`` block ends."""

    def __init__(self, device_index: int, frame_size_px: tuple[int, int], target_fps: int) -> None:
        self.device_index = device_index
        self.frame_size_px = frame_size_px
        self.target_fps = target_fps

    def __enter__(self) -> Webcam:
        raise NotImplementedError("Phase 2, M5")

    def __exit__(self, *exc_info: Any) -> None:
        raise NotImplementedError("Phase 2, M5")

    def frames(self) -> Iterator[Frame]:
        """Yield frames with monotonic timestamps until the camera stops."""
        raise NotImplementedError("Phase 2, M5")
