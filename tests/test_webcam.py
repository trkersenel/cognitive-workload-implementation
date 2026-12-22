import json

import numpy as np
import pytest

from src.config import PROJECT_ROOT
from src.contracts import CoordinateSpace, GazeSample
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


def webcam(*captures, ticks=None):
    waiting = list(captures)
    counter = iter(ticks or range(10**6))
    camera = Webcam(
        0,
        (64, 48),
        30,
        open_capture=lambda _: waiting.pop(0) if waiting else FakeCapture(opened=False),
        clock=lambda: float(next(counter)),
        sleep=lambda _: None,
    )
    return camera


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
