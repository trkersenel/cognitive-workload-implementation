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

from src.eye_tracking.head_position import HeadPlace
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
IN_PLACE = (110, 220, 110)
OUT_OF_PLACE = (60, 150, 255)
PANEL_SIZE = (620, 175)
SMALL_PREVIEW = (240, 135)
LARGE_PREVIEW = (640, 360)
HEAD_SIZE_MM = (156, 224)  # width and height of an average head, centered between the eyes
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
    """Everything the trial screen shows. Positions are screen fractions.

    ``model`` is empty if there are no workload estimates.
    """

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
    head: HeadPlace | None = None
    head_place: HeadPlace | None = None
    head_correction: str = ""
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


def draw_digit(canvas: Image, digit: int) -> None:
    """Draw a digit to look at in the middle of the screen, about 7 mm high on a laptop."""
    import cv2

    style = (cv2.FONT_HERSHEY_SIMPLEX, 1.6)
    (width, height), _ = cv2.getTextSize(str(digit), *style, 3)
    corner = ((canvas.shape[1] - width) // 2, (canvas.shape[0] + height) // 2)
    cv2.putText(canvas, str(digit), corner, *style, TARGET, 3, cv2.LINE_AA)


def _draw_camera(
    canvas: Image, preview: Image | None, left: int, top: int, size: tuple[int, int]
) -> Image:
    """Draw the camera image, or an empty frame without one, and return that part of the canvas."""
    import cv2

    box = canvas[top : top + size[1], left : left + size[0]]
    if preview is None:
        box[:] = (20, 20, 20)
    else:
        # INTER_AREA would look slightly better, but takes 1.6 ms per displayed image.
        box[:] = cv2.resize(preview, (box.shape[1], box.shape[0]), interpolation=cv2.INTER_LINEAR)
    return box


def _draw_head(box: Image, head: HeadPlace, color: Any, dashed: bool) -> None:
    """Draw the outline of a head at its place in the mirrored camera image."""
    import cv2

    height, width = box.shape[:2]
    # The focal length is the width of the image, as in ``measure_face``. A head cannot be nearer.
    scale = width / max(head.z, 150.0)
    x, y = np.clip((-head.x * scale, head.y * scale), -2 * width, 2 * width)
    center = (round(width / 2 + x), round(height / 2 + y))
    axes = (round(HEAD_SIZE_MM[0] / 2 * scale), round(HEAD_SIZE_MM[1] / 2 * scale))
    thickness = max(2, width // 200)
    if not dashed:
        cv2.ellipse(box, center, axes, 0, 0, 360, color, max(1, thickness // 2), cv2.LINE_AA)
        return
    for start in range(0, 360, 15):
        cv2.ellipse(box, center, axes, 0, start, start + 9, color, thickness, cv2.LINE_AA)


def draw_head_guide(
    canvas: Image,
    lines: Sequence[str],
    preview: Image | None,
    place: HeadPlace,
    head: HeadPlace | None,
    correction: str,
) -> None:
    """Draw the screen that brings the head into place, with instructions below. The first line stands out.

    The dashed outline is where the head has to be, the thin one where it is. Both are green once the
    head is in place.
    """
    height, width = canvas.shape[:2]
    size = (min(LARGE_PREVIEW[0], width * 3 // 5), min(LARGE_PREVIEW[1], width * 27 // 80))
    left, top = (width - size[0]) // 2, max(0, height // 2 - size[1] + 40)
    box = _draw_camera(canvas, preview, left, top, size)
    color = OUT_OF_PLACE if correction else IN_PLACE
    _draw_head(box, place, color, dashed=True)
    if head is not None:
        _draw_head(box, head, color, dashed=False)
    status = correction or "your head is in place"
    _write_centered(canvas, status, top + size[1] + 45, 0.9, color)
    for number, line in enumerate(lines):
        style = (0.9, TEXT) if number == 0 else (0.6, DIM_TEXT)
        _write_centered(canvas, line, top + size[1] + 90 + number * 32, *style)


def _write_centered(canvas: Image, text: str, y: int, scale: float, color: Any) -> None:
    import cv2

    (text_width, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    _write(canvas, text, (canvas.shape[1] - text_width) // 2, y, scale, color)


def draw_message(canvas: Image, lines: Sequence[str], preview: Image | None = None) -> None:
    """Draw centered lines of text below the camera image. The first line is the heading."""
    height, width = canvas.shape[:2]
    top = height // 2 - 20 * len(lines)
    if preview is not None:
        w, h = SMALL_PREVIEW
        top = max(top, h + 90)
        _draw_camera(canvas, preview, (width - w) // 2, top - h - 50, SMALL_PREVIEW)
    for number, line in enumerate(lines):
        scale = 0.9 if number == 0 else 0.6
        _write_centered(canvas, line, top + number * 34, scale, TEXT if number == 0 else DIM_TEXT)


def draw_trial(canvas: Image, view: TrialView) -> None:
    """Draw the trial screen: status panel, gaze trail, gaze position and target."""
    import cv2

    if view.show_feedback or view.head_correction:
        _draw_panel(canvas, view)
    if view.show_feedback:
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
    if view.preview is not None or view.head_place is not None:
        box = _draw_camera(canvas, view.preview, x, y, SMALL_PREVIEW)
        color = OUT_OF_PLACE if view.head_correction else IN_PLACE
        if view.head_place is not None:
            _draw_head(box, view.head_place, color, dashed=True)
        if view.head is not None and view.head_correction:
            _draw_head(box, view.head, color, dashed=False)
    left = x + 260
    tracking = "eyes tracked" if view.tracking else "EYES LOST"
    quality = f"valid {view.valid_share:.0%}   {view.fps:.0f} frames/s"
    _write(canvas, f"{tracking}   {quality}", left, y + 20)
    if view.model:
        color = INDICATOR_COLORS[view.indicator]
        cv2.rectangle(canvas, (left, y + 38), (left + 28, y + 66), color, -1)
        _write(canvas, f"workload: {view.indicator.name.lower()}", left + 40, y + 59, 0.7)
        _write(canvas, f"model: {view.model}", left, y + 116, 0.48, DIM_TEXT)
        _write(canvas, view.evidence, left, y + 138, 0.48, DIM_TEXT)
    if view.head_correction:
        _write(canvas, f"HEAD MOVED: {view.head_correction}", left, y + 92, 0.6, OUT_OF_PLACE)
    elif view.reason:
        _write(canvas, view.reason, left, y + 92, 0.48, DIM_TEXT)
