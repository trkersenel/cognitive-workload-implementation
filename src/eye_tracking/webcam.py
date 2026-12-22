"""Camera access. Knows nothing about gaze or workload."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

logger = logging.getLogger(__name__)

MAX_FAILED_READS = 15
RECONNECT_ATTEMPTS = 3


class CameraError(OSError):
    """The camera cannot be opened, or it stopped delivering frames."""


@dataclass(frozen=True, eq=False)
class Frame:
    """One camera image (height, width, 3) in BGR order with its arrival time."""

    frame_id: int
    timestamp_s: float
    image: NDArray[np.uint8]


def _open_with_opencv(device_index: int) -> Any:
    import cv2

    return cv2.VideoCapture(device_index)


class Webcam:
    """Camera that is released when the ``with`` block ends, also after an error.

    Args:
        device_index: 0 is usually the built-in camera.
        frame_size_px: Requested width and height. The camera may choose another size.
        target_fps: Requested frame rate.
        open_capture: Creates the capture object. Tests replace it.
        clock: Monotonic clock in seconds. Everything in a session must share it.
        sleep: Waits between attempts. Tests replace it.
    """

    def __init__(
        self,
        device_index: int,
        frame_size_px: tuple[int, int],
        target_fps: int,
        open_capture: Callable[[int], Any] = _open_with_opencv,
        clock: Callable[[], float] = time.perf_counter,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.device_index = device_index
        self.frame_size_px = frame_size_px
        self.target_fps = target_fps
        self.failed_reads = 0
        self.reconnects = 0
        self._open_capture = open_capture
        self._clock = clock
        self._sleep = sleep
        self._capture: Any = None

    def __enter__(self) -> Webcam:
        self._open()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._release()

    def _open(self) -> None:
        import cv2

        capture = self._open_capture(self.device_index)
        if not capture.isOpened():
            capture.release()
            raise CameraError(
                f"Camera {self.device_index} cannot be opened. On macOS, allow camera access for "
                "the program that runs Python (Terminal, VS Code) in System Settings > Privacy & "
                "Security > Camera, restart that program, and close other apps using the camera."
            )
        width, height = self.frame_size_px
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        capture.set(cv2.CAP_PROP_FPS, self.target_fps)
        # A long queue inside the driver would deliver old images. Not every driver obeys.
        capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self._capture = capture

    def _release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def _reconnect(self) -> None:
        self._release()
        for attempt in range(1, RECONNECT_ATTEMPTS + 1):
            logger.warning("Camera stopped, reconnecting (%d/%d)", attempt, RECONNECT_ATTEMPTS)
            self._sleep(1.0)
            try:
                self._open()
            except CameraError:
                continue
            self.reconnects += 1
            return
        raise CameraError(f"Camera {self.device_index} was disconnected")

    def frames(self) -> Iterator[Frame]:
        """Yield frames until the caller stops. Each call blocks until the next frame arrives.

        Single failed reads are skipped. After ``MAX_FAILED_READS`` in a row the camera is opened
        again, and ``CameraError`` is raised if that fails too.
        """
        if self._capture is None:
            raise RuntimeError("Use the camera inside a 'with' block")
        frame_id = 0
        failures = 0
        while self._capture is not None:
            ok, image = self._capture.read()
            timestamp = self._clock()
            if not ok or image is None:
                self.failed_reads += 1
                failures += 1
                if failures >= MAX_FAILED_READS:
                    self._reconnect()
                    failures = 0
                else:
                    self._sleep(0.01)
                continue
            failures = 0
            yield Frame(frame_id, timestamp, image)
            frame_id += 1
