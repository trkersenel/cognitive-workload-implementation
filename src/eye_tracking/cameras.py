"""Finds the right camera on macOS without switching any on.

OpenCV only knows cameras by number. It sorts them by their system identifier, so the numbers change when
an iPhone comes near: macOS then offers it as a camera (Continuity Camera), and number 0 may be the phone.
This module reads the same list that OpenCV reads, with names, and finds the number of the wanted camera.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

BUILT_IN = "built_in"
FRAMEWORK = "/System/Library/Frameworks/AVFoundation.framework/AVFoundation"
BUILT_IN_TRANSPORT = b"bltn"


class CameraError(OSError):
    """The camera cannot be found or opened, or it stopped delivering frames."""


@dataclass(frozen=True)
class CameraInfo:
    """One camera as macOS describes it."""

    name: str
    unique_id: str
    built_in: bool


class _ObjectiveC:
    """The few calls to Apple's Objective-C runtime that are needed here."""

    def __init__(self) -> None:
        self.runtime = ctypes.CDLL(ctypes.util.find_library("objc"))
        self.framework = ctypes.CDLL(FRAMEWORK)
        self.runtime.objc_getClass.restype = ctypes.c_void_p
        self.runtime.objc_getClass.argtypes = [ctypes.c_char_p]
        self.runtime.sel_registerName.restype = ctypes.c_void_p
        self.runtime.sel_registerName.argtypes = [ctypes.c_char_p]
        self.runtime.objc_autoreleasePoolPush.restype = ctypes.c_void_p
        self.runtime.objc_autoreleasePoolPop.argtypes = [ctypes.c_void_p]

    def send(
        self,
        receiver: int | None,
        method: str,
        *values: Any,
        result: Any = ctypes.c_void_p,
        types: Sequence[Any] = (),
    ) -> Any:
        """Call a method. ``types`` are the C types of ``values``."""
        signature = ctypes.CFUNCTYPE(result, ctypes.c_void_p, ctypes.c_void_p, *types)
        call = signature(("objc_msgSend", self.runtime))
        return call(receiver, self.runtime.sel_registerName(method.encode()), *values)

    def text(self, receiver: int, method: str) -> str:
        """Call a method that returns a string."""
        string = self.send(receiver, method)
        return self.send(string, "UTF8String", result=ctypes.c_char_p).decode()

    def flag(self, receiver: int, method: str) -> bool:
        """Call a method that returns a truth value. False if this macOS does not have it."""
        selector = self.runtime.sel_registerName(method.encode())
        known = self.send(
            receiver,
            "respondsToSelector:",
            selector,
            result=ctypes.c_bool,
            types=[ctypes.c_void_p],
        )
        return bool(known and self.send(receiver, method, result=ctypes.c_bool))


def list_cameras() -> list[CameraInfo]:
    """Return all cameras in the order in which OpenCV numbers them.

    Returns an empty list on other systems and if macOS does not answer. No camera is opened.
    """
    if sys.platform != "darwin":
        return []
    try:
        objc = _ObjectiveC()
        pool = objc.runtime.objc_autoreleasePoolPush()
        try:
            return _read_cameras(objc)
        finally:
            objc.runtime.objc_autoreleasePoolPop(pool)
    except (OSError, AttributeError, ValueError) as error:
        logger.warning("The list of cameras cannot be read: %s", error)
        return []


def _read_cameras(objc: _ObjectiveC) -> list[CameraInfo]:
    device_class = objc.runtime.objc_getClass(b"AVCaptureDevice")
    cameras = []
    for kind in ("AVMediaTypeVideo", "AVMediaTypeMuxed"):  # the two that OpenCV asks for
        media_type = ctypes.c_void_p.in_dll(objc.framework, kind).value
        devices = objc.send(
            device_class, "devicesWithMediaType:", media_type, types=[ctypes.c_void_p]
        )
        for index in range(objc.send(devices, "count", result=ctypes.c_ulong)):
            device = objc.send(devices, "objectAtIndex:", index, types=[ctypes.c_ulong])
            transport = objc.send(device, "transportType", result=ctypes.c_uint32)
            cameras.append(
                CameraInfo(
                    name=objc.text(device, "localizedName"),
                    unique_id=objc.text(device, "uniqueID"),
                    # A phone can describe its camera as "built-in" too, so both are checked.
                    built_in=transport.to_bytes(4, "big") == BUILT_IN_TRANSPORT
                    and not objc.flag(device, "isContinuityCamera"),
                )
            )
    return sorted(cameras, key=lambda camera: camera.unique_id)


def select_camera(cameras: Sequence[CameraInfo], wanted: str | int) -> int:
    """Return OpenCV's number of a camera.

    Args:
        cameras: Result of ``list_cameras``.
        wanted: ``built_in``, a camera's name or part of it, or directly a number.
    """
    if isinstance(wanted, int):
        return wanted
    if wanted == BUILT_IN:
        if not cameras:
            return 0  # nothing is known about the cameras, so this is the best guess
        matches = [number for number, camera in enumerate(cameras) if camera.built_in][:1]
    else:
        names = [camera.name.casefold() for camera in cameras]
        name = wanted.casefold()
        matches = [i for i, n in enumerate(names) if n == name]
        matches = matches or [i for i, n in enumerate(names) if name in n]
    if len(matches) == 1:
        return matches[0]
    found = ", ".join(camera.name for camera in cameras) or "none"
    problem = "Several cameras match" if matches else "There is no camera"
    raise CameraError(f"{problem} '{wanted}'. Set webcam.camera in the configuration. Found: {found}")
