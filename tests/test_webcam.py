import json
import sys
import threading
import time

import numpy as np
import pytest

from src.config import PROJECT_ROOT
from src.contracts import CoordinateSpace, GazeSample
from src.eye_tracking.cameras import CameraInfo, list_cameras, select_camera
from src.eye_tracking.feeds import SimulatedFeed, WebcamFeed
from src.eye_tracking.gaze_estimation import (
    FaceLandmarkGazeEstimator,
    PoseFit,
    eye_openness,
    gazetimation_arrows,
)
from src.eye_tracking.webcam import MAX_FAILED_READS, CameraError, Frame, Webcam

IMAGE = np.zeros((48, 64, 3), dtype=np.uint8)


class FakeCapture:
    """Delivers a list of images. None stands for a failed read. Then it fails for ever."""

    def __init__(self, images=(), opened=True):
        self.images = list(images)
        self.opened = opened
        self.released = False

    def isOpened(self):  # noqa: N802, OpenCV's name
        return self.opened

    def set(self, *_):
        return True

    def read(self):
        image = self.images.pop(0) if self.images else None
        return image is not None, image

    def release(self):
        self.released = True


def webcam(*captures, ticks=None, find_cameras=lambda: [], camera=0):
    waiting = list(captures)
    counter = iter(ticks or range(10**6))
    return Webcam(
        camera,
        (64, 48),
        30,
        open_capture=lambda _: waiting.pop(0) if waiting else FakeCapture(opened=False),
        clock=lambda: float(next(counter)),
        find_cameras=find_cameras,
        wait=lambda _: None,
    )


def test_camera_that_cannot_be_opened_explains_the_permission():
    capture = FakeCapture(opened=False)
    with pytest.raises(CameraError, match="Privacy & Security"), webcam(capture):
        pass
    assert capture.released


def test_camera_is_released_after_an_error():
    capture = FakeCapture([IMAGE])
    with pytest.raises(KeyError), webcam(capture):
        raise KeyError
    assert capture.released


def test_frames_have_numbers_and_increasing_times_and_failed_reads_are_skipped():
    with webcam(FakeCapture([IMAGE, None, IMAGE, IMAGE])) as camera:
        frames = camera.frames()
        received = [next(frames) for _ in range(3)]
    assert [f.frame_id for f in received] == [0, 1, 2]
    assert [f.timestamp_s for f in received] == [0, 2, 3]
    assert camera.failed_reads == 1


def test_camera_reconnects_and_reports_a_lasting_disconnection():
    first, second = FakeCapture([IMAGE]), FakeCapture([IMAGE])
    with webcam(first, second) as camera:
        frames = camera.frames()
        assert next(frames).frame_id == 0
        assert next(frames).frame_id == 1  # from the second capture
        assert first.released and camera.reconnects == 1
        assert camera.failed_reads == MAX_FAILED_READS
        with pytest.raises(CameraError, match="disconnected"):
            next(frames)


MAC = CameraInfo("FaceTime HD Camera", "EAB7", built_in=True)
PHONE = CameraInfo("Anna's iPhone Camera", "0ABD", built_in=False)


def test_built_in_camera_is_found_with_and_without_a_phone():
    assert select_camera([MAC], "built_in") == 0
    assert select_camera([PHONE, MAC], "built_in") == 1
    assert select_camera([], "built_in") == 0  # other systems do not list cameras


def test_camera_can_be_chosen_by_name_or_number():
    assert select_camera([PHONE, MAC], "iphone") == 0
    assert select_camera([PHONE, MAC], "FaceTime HD Camera") == 1
    assert select_camera([PHONE, MAC], 0) == 0


@pytest.mark.parametrize(
    ("cameras", "wanted", "message"),
    [
        ([PHONE], "built_in", "no camera.*Anna's iPhone"),
        ([MAC], "iphone", "no camera.*FaceTime"),
        ([PHONE, MAC], "camera", "Several"),
    ],
)
def test_unclear_choice_lists_the_cameras(cameras, wanted, message):
    with pytest.raises(CameraError, match=message):
        select_camera(cameras, wanted)


def record_numbers(camera):
    """Keep the numbers with which a webcam opens its captures."""
    numbers = []
    original = camera._open_capture
    camera._open_capture = lambda number: (numbers.append(number), original(number))[1]
    return numbers


def test_phone_that_connects_while_opening_is_not_used():
    lists = iter([[MAC], [PHONE, MAC], [PHONE, MAC], [PHONE, MAC]])
    wrong, right = FakeCapture([IMAGE]), FakeCapture([IMAGE])
    camera = webcam(wrong, right, find_cameras=lambda: next(lists), camera="built_in")
    numbers = record_numbers(camera)
    with camera:
        assert numbers == [0, 1]
        assert wrong.released and not right.released
        assert camera.name == MAC.name


def test_reconnecting_looks_up_the_camera_again():
    connected = [MAC]
    camera = webcam(
        FakeCapture([IMAGE]),
        FakeCapture([IMAGE]),
        find_cameras=lambda: list(connected),
        camera="built_in",
    )
    numbers = record_numbers(camera)
    with camera:
        frames = camera.frames()
        next(frames)
        connected.insert(0, PHONE)
        next(frames)
    assert numbers == [0, 1]


def test_list_of_cameras_that_never_settles_is_an_error():
    lists = iter([[MAC], [PHONE, MAC]] * 3)
    captures = [FakeCapture() for _ in range(3)]
    camera = webcam(*captures, find_cameras=lambda: next(lists), camera="built_in")
    with pytest.raises(CameraError, match="keeps changing"), camera:
        pass
    assert all(capture.released for capture in captures)


@pytest.mark.skipif(sys.platform != "darwin", reason="reads the list of macOS")
def test_macos_lists_its_cameras_in_opencvs_order():
    cameras = list_cameras()  # opens nothing, and a Mac may have no camera
    assert [c.unique_id for c in cameras] == sorted(c.unique_id for c in cameras)
    assert all(c.name for c in cameras)


class FakeEstimator:
    landmarks_px = None
    closed = False

    def estimate(self, frame: Frame) -> GazeSample:
        return GazeSample(
            frame.frame_id, frame.timestamp_s, 1.0, 2.0, CoordinateSpace.CAMERA_PX, 1.0, True
        )

    def close(self):
        self.closed = True


def test_webcam_feed_delivers_all_samples_and_then_the_camera_error():
    estimator = FakeEstimator()
    feed = WebcamFeed(webcam(FakeCapture([IMAGE] * 5)), estimator)
    feed._thread.join(timeout=5)
    assert [o.sample.frame_id for o in feed.poll()] == [0, 1, 2, 3, 4]
    with pytest.raises(CameraError, match="disconnected"):
        feed.poll()
    assert feed.preview.shape == (135, 240, 3)
    feed.close()
    assert estimator.closed


class SilentCapture(FakeCapture):
    """A phone that stops sending images: every further read waits and fails, as in OpenCV."""

    reading = False
    released_during_read = None
    released_by = None

    def read(self):
        if self.images:
            return super().read()
        self.reading = True
        time.sleep(0.2)
        self.reading = False
        return False, None

    def release(self):
        self.released_during_read = self.reading
        self.released_by = threading.current_thread().name
        super().release()


def test_camera_is_never_released_during_a_read():
    """Doing so crashed Python when a phone camera had stopped sending images."""
    capture = SilentCapture([IMAGE])
    estimator = FakeEstimator()
    feed = WebcamFeed(webcam(capture), estimator)
    time.sleep(0.1)
    assert capture.reading
    started = time.perf_counter()
    feed.close()
    assert time.perf_counter() - started < 1
    assert capture.released and capture.released_during_read is False
    assert capture.released_by == "webcam"
    assert estimator.closed


def test_camera_that_hangs_is_left_alone(monkeypatch, caplog):
    monkeypatch.setattr("src.eye_tracking.feeds.CLOSE_TIMEOUT_S", 0.01)
    capture = SilentCapture([IMAGE])
    feed = WebcamFeed(webcam(capture), FakeEstimator())
    time.sleep(0.05)
    feed.close()
    assert "does not respond" in caplog.text
    feed._thread.join(timeout=5)
    assert capture.released_during_read is False


def test_raw_video_is_written_only_when_a_path_is_given(tmp_path):
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    for path in (None, tmp_path / "video.mp4"):
        feed = WebcamFeed(webcam(FakeCapture([image] * 5)), FakeEstimator(), video_path=path)
        feed._thread.join(timeout=5)
        feed.close()
        assert [p.name for p in tmp_path.iterdir()] == ([] if path is None else ["video.mp4"])


def reference():
    path = PROJECT_ROOT / "tests" / "gazetimation_reference.json"
    return json.loads(path.read_text(encoding="utf-8"))


def reference_landmarks(face):
    landmarks = np.zeros((478, 2))
    for index, xy in face["landmarks"].items():
        landmarks[int(index)] = xy
    return landmarks


def test_port_gives_the_numbers_of_the_original_library():
    data = reference()
    for face in data["faces"]:
        pupils, gaze = gazetimation_arrows(
            reference_landmarks(face), *data["frame_size"], PoseFit.LIBRARY
        )
        np.testing.assert_allclose(pupils, face["pupils"], atol=1e-9)
        np.testing.assert_allclose(gaze, face["gaze_points"], atol=1e-6)


@pytest.mark.parametrize("axis", [0, 1])
def test_least_squares_gaze_follows_the_iris(axis):
    data = reference()
    landmarks = reference_landmarks(data["faces"][0])
    arrows = []
    for shift in np.linspace(-2, 2, 9):
        moved = landmarks.copy()
        moved[[468, 473], axis] += shift
        pupils, gaze = gazetimation_arrows(moved, *data["frame_size"], PoseFit.LEAST_SQUARES)
        arrows.append((gaze - pupils).mean(axis=0)[axis])
    assert np.all(np.diff(arrows) > 0)


def test_library_fit_can_fail_where_least_squares_does_not():
    data = reference()
    landmarks = reference_landmarks(data["faces"][0])
    landmarks[4] += (25, 0)  # a face that differs from the library's model
    landmarks[33] += (0, 20)
    landmarks[287] -= (15, 10)
    size = data["frame_size"]
    assert gazetimation_arrows(landmarks, *size, PoseFit.LIBRARY) is None
    assert gazetimation_arrows(landmarks, *size, PoseFit.LEAST_SQUARES) is not None


@pytest.mark.parametrize(("lid_distance", "expected"), [(0, 0.0), (5, 0.5), (10, 1.0), (14, 1.0)])
def test_eye_openness_compares_lid_distance_with_eye_width(lid_distance, expected):
    landmarks = np.zeros((478, 2))
    for upper, lower, outer, inner in ((159, 145, 33, 133), (386, 374, 263, 362)):
        landmarks[lower] = (20, lid_distance)
        landmarks[upper] = (20, 0)
        landmarks[outer], landmarks[inner] = (0, 0), (40, 0)
    assert eye_openness(landmarks) == pytest.approx(expected)


def test_missing_face_model_names_the_command(tmp_path):
    with pytest.raises(FileNotFoundError, match="download-face-model"):
        FaceLandmarkGazeEstimator(tmp_path / "none.task", 0.5)


def test_face_detector_reports_an_image_without_a_face_as_lost(config):
    path = PROJECT_ROOT / config.get("webcam.face_model")
    if not path.is_file():
        pytest.skip("face model not downloaded")
    estimator = FaceLandmarkGazeEstimator(path, 0.5)
    try:
        sample = estimator.estimate(Frame(7, 1.0, np.zeros((480, 640, 3), dtype=np.uint8)))
    finally:
        estimator.close()
    result = sample.to_dict()
    assert result["tracking_valid"] is False and np.isnan(result["gaze_x"])
    assert sample.frame_id == 7 and result["timestamp"] == 1.0 and result["confidence"] == 0


def test_sample_dictionary_has_the_agreed_keys():
    sample = GazeSample(0, 0.0, 0.0, 0.0, CoordinateSpace.NORMALIZED, 0.0, True)
    assert sample.to_dict() == {
        "timestamp": 0.0,
        "gaze_x": 0.0,
        "gaze_y": 0.0,
        "confidence": 0.0,
        "tracking_valid": True,
    }


def test_simulated_feed_runs_at_its_rate_with_blinks_and_drops():
    now = [0.0]
    feed = SimulatedFeed(lambda: now[0], drop_share=0.1, blink_every_s=2)
    feed.look_at(lambda _: np.array([0.5, 0.5]))
    now[0] = 20.0
    samples = [o.sample for o in feed.poll()]
    assert 480 < len(samples) < 590
    assert np.all(np.diff([s.timestamp_s for s in samples]) > 0)
    assert 0.02 < np.mean([not s.valid for s in samples]) < 0.3
    assert feed.poll() == []
