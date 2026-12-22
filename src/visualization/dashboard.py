"""The minimal interface of the webcam application, drawn with OpenCV."""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

from src.realtime import Indicator

logger = logging.getLogger(__name__)

Image = NDArray[np.uint8]

# Colors in OpenCV's order: blue, green, red.
BACKGROUND = (32, 32, 32)
TEXT = (235, 235, 235)
DIM_TEXT = (165, 165, 165)
TARGET = (255, 255, 255)
GAZE = (60, 190, 255)
INDICATOR_COLORS = {
    Indicator.LOW: (80, 175, 76),
    Indicator.HIGH: (60, 60, 220),
    Indicator.UNCERTAIN: (140, 140, 140),
}
PANEL_SIZE = (620, 175)
DEFAULT_SCREEN_PX = (1440, 900)
DEFAULT_SCREEN_MM = (286.9, 179.3)  # 13.3 inch MacBook Air

KEY_NONE = -1
KEY_SPACE = 32
QUIT_KEYS = (27, ord("q"))


@dataclass(frozen=True)
class ScreenInfo:
    """Size of the main screen in points and millimetres."""

    size_px: tuple[int, int]
    size_mm: tuple[float, float]
    measured: bool


def read_screen_info() -> ScreenInfo:
    """Ask macOS for the size of the main screen. Falls back to a 13 inch MacBook Air."""

    class Pair(ctypes.Structure):
        _fields_ = [("first", ctypes.c_double), ("second", ctypes.c_double)]

    class Rectangle(ctypes.Structure):
        _fields_ = [("origin", Pair), ("size", Pair)]

    if sys.platform == "darwin":
        try:
            graphics = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
            graphics.CGMainDisplayID.restype = ctypes.c_uint32
            graphics.CGDisplayScreenSize.restype = Pair
            graphics.CGDisplayScreenSize.argtypes = [ctypes.c_uint32]
            graphics.CGDisplayBounds.restype = Rectangle
            graphics.CGDisplayBounds.argtypes = [ctypes.c_uint32]
            screen = graphics.CGMainDisplayID()
            mm, points = graphics.CGDisplayScreenSize(screen), graphics.CGDisplayBounds(screen).size
            if min(mm.first, mm.second, points.first, points.second) > 0:
                size_px = (int(points.first), int(points.second))
                return ScreenInfo(size_px, (mm.first, mm.second), True)
        except (OSError, AttributeError, TypeError):
            pass
    logger.warning("The screen size is unknown. Errors in millimetres assume a 13 inch MacBook Air")
    return ScreenInfo(DEFAULT_SCREEN_PX, DEFAULT_SCREEN_MM, False)


class Display(Protocol):
    """Where images are shown and keys are read. Tests replace it."""

    size_px: tuple[int, int]

    def show(self, canvas: Image) -> int:
        """Show an image and return the pressed key, or ``KEY_NONE``."""
        ...

    def close(self) -> None:
        """Close the window."""
        ...


class OpenCvDisplay:
    """A window with OpenCV. macOS only allows it in the main thread."""

    TITLE = "Cognitive workload"

    def __init__(self, size_px: tuple[int, int], fullscreen: bool = True) -> None:
        import cv2

        self.size_px = size_px
        self._cv2 = cv2
        cv2.namedWindow(self.TITLE, cv2.WINDOW_NORMAL)
        if fullscreen:
            cv2.setWindowProperty(self.TITLE, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        else:
            cv2.resizeWindow(self.TITLE, *size_px)

    def show(self, canvas: Image) -> int:
        self._cv2.imshow(self.TITLE, canvas)
        key = self._cv2.waitKey(1)
        return KEY_NONE if key == -1 else key & 0xFF

    def close(self) -> None:
        self._cv2.destroyAllWindows()
        self._cv2.waitKey(1)


@dataclass
class TrialView:
    """Everything the trial screen shows. Positions are screen fractions."""

    target: tuple[float, float]
    gaze: tuple[float, float] | None = None
    trail: Sequence[tuple[float, float]] = ()
    preview: Image | None = None
    tracking: bool = False
    fps: float = 0.0
    valid_share: float = 0.0
    indicator: Indicator = Indicator.UNCERTAIN
    reason: str = ""
    model: str = ""
    evidence: str = ""
    simulated: bool = False
    show_feedback: bool = True
    panel_at: tuple[float, float] = field(default=(0.5, 0.5))


def new_canvas(size_px: tuple[int, int]) -> Image:
    """Return an empty image of the given width and height."""
    canvas = np.empty((size_px[1], size_px[0], 3), dtype=np.uint8)
    canvas[:] = BACKGROUND
    return canvas


def _to_pixels(canvas: Image, xy: Sequence[float]) -> tuple[int, int]:
    # Webcam gaze can lie far outside the screen, and OpenCV rejects very large numbers.
    x, y = np.clip(np.asarray(xy, dtype=np.float64), -1, 2)
    return round(x * canvas.shape[1]), round(y * canvas.shape[0])


def _write(
    canvas: Image, text: str, x: int, y: int, scale: float = 0.55, color: Any = TEXT
) -> None:
    import cv2

    cv2.putText(canvas, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def draw_target(canvas: Image, xy: Sequence[float], progress: float | None = None) -> None:
    """Draw the target: a white disc with a dark center to fixate, optionally with a progress ring."""
    import cv2

    center = _to_pixels(canvas, xy)
    cv2.circle(canvas, center, 14, TARGET, -1, cv2.LINE_AA)
    cv2.circle(canvas, center, 4, BACKGROUND, -1, cv2.LINE_AA)
    if progress is not None:
        cv2.ellipse(canvas, center, (22, 22), -90, 0, 360 * progress, GAZE, 3, cv2.LINE_AA)


def draw_message(canvas: Image, lines: Sequence[str], preview: Image | None = None) -> None:
    """Draw centered lines of text below the camera image. The first line is the heading."""
    import cv2

    height, width = canvas.shape[:2]
    top = height // 2 - 20 * len(lines)
    if preview is not None:
        h, w = preview.shape[:2]
        top = max(top, h + 90)
        canvas[top - h - 50 : top - 50, (width - w) // 2 : (width - w) // 2 + w] = preview
    for number, line in enumerate(lines):
        scale = 0.9 if number == 0 else 0.6
        (text_width, _), _ = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        color = TEXT if number == 0 else DIM_TEXT
        _write(canvas, line, (width - text_width) // 2, top + number * 34, scale, color)


def draw_trial(canvas: Image, view: TrialView) -> None:
    """Draw the trial screen: status panel, gaze trail, gaze position and target."""
    import cv2

    if view.show_feedback:
        _draw_panel(canvas, view)
        if len(view.trail) > 1:
            points = np.array([_to_pixels(canvas, xy) for xy in view.trail], dtype=np.int32)
            cv2.polylines(canvas, [points], False, GAZE, 1, cv2.LINE_AA)
        if view.gaze is not None:
            cv2.circle(canvas, _to_pixels(canvas, view.gaze), 10, GAZE, 2, cv2.LINE_AA)
    draw_target(canvas, view.target)
    if view.simulated:
        _write(canvas, "SIMULATED GAZE - NOT A PERSON", 20, canvas.shape[0] - 20, 0.6, GAZE)


def _draw_panel(canvas: Image, view: TrialView) -> None:
    import cv2

    width, height = PANEL_SIZE
    x, y = _to_pixels(canvas, view.panel_at)
    x, y = max(0, x - width // 2), max(0, y - height // 2)
    if view.preview is not None:
        h, w = view.preview.shape[:2]
        canvas[y : y + h, x : x + w] = view.preview
    left = x + 260
    tracking = "eyes tracked" if view.tracking else "EYES LOST"
    quality = f"valid {view.valid_share:.0%}   {view.fps:.0f} frames/s"
    _write(canvas, f"{tracking}   {quality}", left, y + 20)
    cv2.rectangle(canvas, (left, y + 38), (left + 28, y + 66), INDICATOR_COLORS[view.indicator], -1)
    label = f"workload: {view.indicator.name.lower()}"
    _write(canvas, label, left + 40, y + 59, 0.7)
    if view.reason:
        _write(canvas, view.reason, left, y + 92, 0.48, DIM_TEXT)
    _write(canvas, f"model: {view.model}", left, y + 116, 0.48, DIM_TEXT)
    _write(canvas, view.evidence, left, y + 138, 0.48, DIM_TEXT)
