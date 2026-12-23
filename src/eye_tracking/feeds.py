"""Sources of live gaze: the webcam and a simulation.

A feed never blocks the caller. ``poll`` returns what has arrived since the last call.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from src.contracts import CoordinateSpace, FaceMeasurement, FloatArray, GazeSample
from src.eye_tracking.gaze_estimation import PUPIL_LANDMARKS, FaceLandmarkGazeEstimator
from src.eye_tracking.webcam import Frame, Webcam

logger = logging.getLogger(__name__)

PREVIEW_SIZE = (640, 360)
MAX_WAITING_SAMPLES = 300  # ten seconds at 30 frames per second
CLOSE_TIMEOUT_S = 5.0  # OpenCV gives up a read after one second


@dataclass(frozen=True)
class Observation:
    """An uncalibrated gaze sample, the time it took to compute it, and the face behind it."""

    sample: GazeSample
    gaze_latency_s: float
    face: FaceMeasurement | None = None


class GazeFeed(Protocol):
    """A live source of gaze."""

    source: str
    preview: NDArray[np.uint8] | None

    def poll(self) -> list[Observation]:
        """Return new observations in order. Raises ``CameraError`` if the source failed."""
        ...

    def look_at(self, target: Callable[[float], FloatArray] | None) -> None:
        """Tell a simulation what is on the screen. A camera ignores it."""
        ...

    def describe(self) -> dict[str, Any]:
        """Return facts about the source for the session file."""
        ...

    def close(self) -> None:
        """Release the source."""
        ...


class WebcamFeed:
    """Reads the camera and estimates gaze in a thread of its own.

    Reading a frame blocks for up to 33 ms. In one thread with the display, the target could only move
    with every camera frame, and drawing could delay the camera. OpenCV and MediaPipe release Python's
    global lock while they work, so two threads really run at the same time. Only gaze samples wait in
    a queue, never images.

    Args:
        webcam: Camera, not opened yet.
        estimator: Gaze estimator.
        clock: Same clock as the camera's.
        video_path: Records the raw video if given. Off by default, because it shows a person.
    """

    source = "webcam"

    def __init__(
        self,
        webcam: Webcam,
        estimator: FaceLandmarkGazeEstimator,
        clock: Callable[[], float] = time.perf_counter,
        video_path: Path | None = None,
    ) -> None:
        self.preview: NDArray[np.uint8] | None = None
        self.dropped_samples = 0
        self._webcam = webcam
        self._estimator = estimator
        self._clock = clock
        self._video_path = video_path
        self._image_size: tuple[int, int] | None = None
        self._waiting: deque[Observation] = deque()
        self._lock = threading.Lock()
        self._error: Exception | None = None
        webcam.__enter__()  # opens the camera here, so that a failure reaches the caller
        self._thread = threading.Thread(target=self._run, name="webcam", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        video: Any = None
        try:
            for frame in self._webcam.frames():
                sample = self._estimator.estimate(frame)
                latency = self._clock() - frame.timestamp_s
                observation = Observation(sample, latency, self._estimator.face)
                with self._lock:
                    self._waiting.append(observation)
                    if len(self._waiting) > MAX_WAITING_SAMPLES:
                        self._waiting.popleft()
                        self.dropped_samples += 1
                self._image_size = (frame.image.shape[1], frame.image.shape[0])
                self.preview = self._draw_preview(frame)
                if self._video_path is not None:
                    video = video or self._open_video()
                    video.write(frame.image)
        except Exception as error:  # handed over to the main thread by poll()
            self._error = error
        finally:
            # Released here and not in close(), because nobody may do it during a read.
            if video is not None:
                video.release()
            self._webcam.__exit__(None, None, None)
            self._estimator.close()

    def _open_video(self) -> Any:
        import cv2

        logger.warning("Recording raw video to %s", self._video_path)
        codec = cv2.VideoWriter_fourcc(*"mp4v")
        fps = self._webcam.target_fps
        return cv2.VideoWriter(str(self._video_path), codec, fps, self._image_size)

    def _draw_preview(self, frame: Frame) -> NDArray[np.uint8]:
        import cv2

        small = cv2.resize(frame.image, PREVIEW_SIZE, interpolation=cv2.INTER_AREA)
        landmarks = self._estimator.landmarks_px
        if landmarks is not None:
            scale = np.array(PREVIEW_SIZE) / (frame.image.shape[1], frame.image.shape[0])
            for x, y in landmarks[list(PUPIL_LANDMARKS)] * scale:
                cv2.circle(small, (int(x), int(y)), 7, (80, 220, 80), 2, cv2.LINE_AA)
        return cv2.flip(small, 1)  # people expect to see themselves as in a mirror

    def poll(self) -> list[Observation]:
        with self._lock:
            observations = list(self._waiting)
            self._waiting.clear()
        if not observations and self._error is not None:
            raise self._error
        return observations

    def look_at(self, target: Callable[[float], FloatArray] | None) -> None:
        """Does nothing: real eyes look where they want."""

    def describe(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "camera": self._webcam.name,
            "image_size_px": self._image_size,
            "failed_reads": self._webcam.failed_reads,
            "reconnects": self._webcam.reconnects,
            "dropped_samples": self.dropped_samples,
        }

    def close(self) -> None:
        self._webcam.stop()
        self._thread.join(timeout=CLOSE_TIMEOUT_S)
        if self._thread.is_alive():
            logger.warning("The camera does not respond. It is released when the program ends")


class SimulatedFeed:
    """Invented gaze that follows the target. It tests the software and says nothing about people.

    Every session with this source is marked as ``simulated`` in all files and on the screen.

    Args:
        clock: Clock of the session.
        fps: Frame rate of the simulated camera.
        noise: Gaze noise, standard deviation per axis as a fraction of the screen width.
        lag_s: How far the eyes are behind the target.
        blink_every_s: Average time between blinks of 0.2 s. 0 disables them.
        drop_share: Share of camera frames that are missing.
        seed: Seed of all random numbers.
    """

    source = "simulated"
    BLINK_S = 0.2
    # Camera pixels per screen fraction, similar to a face 55 cm in front of a 13 inch laptop.
    GAIN = np.array([[-130.0, 4.0], [3.0, 85.0]])
    OFFSET = np.array([3.0, -20.0])
    # A head that never moves, at the place where the application wants it.
    FACE = FaceMeasurement(0, 0, 0, 0, 0, 650, 0, 0, 0, 0)

    def __init__(
        self,
        clock: Callable[[], float],
        fps: float = 30.0,
        noise: float = 0.02,
        lag_s: float = 0.1,
        blink_every_s: float = 5.0,
        drop_share: float = 0.01,
        seed: int = 0,
    ) -> None:
        self.preview: NDArray[np.uint8] | None = None
        self.fps = fps
        self.noise = noise
        self.lag_s = lag_s
        self.blink_every_s = blink_every_s
        self.drop_share = drop_share
        self._clock = clock
        self._rng = np.random.default_rng(seed)
        self._target: Callable[[float], FloatArray] | None = None
        self._frame_id = 0
        self._next_s = clock()
        self._blink_until = -np.inf

    def look_at(self, target: Callable[[float], FloatArray] | None) -> None:
        self._target = target

    def poll(self) -> list[Observation]:
        observations = []
        now = self._clock()
        while self._next_s <= now:
            time_s = self._next_s
            # Camera frames are not perfectly regular.
            self._next_s += (1 + self._rng.uniform(-0.1, 0.1)) / self.fps
            if self._rng.random() < self.drop_share:
                continue
            observations.append(Observation(self._sample(time_s), 0.0, self.FACE))
            self._frame_id += 1
        return observations

    def _sample(self, time_s: float) -> GazeSample:
        if self.blink_every_s and self._rng.random() < 1 / (self.fps * self.blink_every_s):
            self._blink_until = time_s + self.BLINK_S
        if time_s < self._blink_until or self._target is None:
            return GazeSample.lost(self._frame_id, time_s, CoordinateSpace.CAMERA_PX)
        # The screen is about 1.6 times as wide as high. The noise is equal in both directions.
        spread = self.noise * np.array([1.0, 1.6])
        seen = np.asarray(self._target(time_s - self.lag_s)) + self._rng.normal(0, spread)
        x, y = self.GAIN @ (seen - 0.5) + self.OFFSET
        return GazeSample(
            self._frame_id, time_s, float(x), float(y), CoordinateSpace.CAMERA_PX, 1.0, True
        )

    def describe(self) -> dict[str, Any]:
        return {"source": self.source, "noise": self.noise, "lag_s": self.lag_s, "fps": self.fps}

    def close(self) -> None:
        """Nothing to release."""
