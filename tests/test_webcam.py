import json
import sys
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

import src.eye_tracking.gaze_estimation as gaze_estimation
from src.config import PROJECT_ROOT
from src.contracts import CoordinateSpace, FaceMeasurement, GazeSample
from src.eye_tracking.cameras import CameraInfo, list_cameras, select_camera
from src.eye_tracking.feeds import SimulatedFeed, WebcamFeed
from src.eye_tracking.gaze_estimation import (
    CORNER_TO_CENTER,
    EYE_RADIUS,
    FACE_LANDMARKS,
    FACE_MODEL,
    MEDIAPIPE_FIELD_OF_VIEW,
    PUPIL_LANDMARKS,
    FaceLandmarkGazeEstimator,
    GazeModel,
    PoseFit,
    RestingMouth,
    eye_openness,
    gazetimation_arrows,
    head_compensated_gaze,
    measure_face,
    repeat_gaze,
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
    face = FaceMeasurement(*range(10))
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
    observations = feed.poll()
    assert [o.sample.frame_id for o in observations] == [0, 1, 2, 3, 4]
    assert all(o.face is FakeEstimator.face for o in observations)
    with pytest.raises(CameraError, match="disconnected"):
        feed.poll()
    assert feed.preview.shape == (360, 640, 3)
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


def looking_at(target_mm, yaw=0.0, pitch=0.0, position=(0.0, 0.0, 550.0), chin_mm=0.0):
    """Landmarks and head matrix of a head whose eyes look at a point in the plane of the camera.

    All in image axes: x right, y down, z away from the camera. Angles in degrees, lengths in mm. Speaking
    lowers the chin by ``chin_mm`` and brings the corners of the mouth closer together by the same length.
    """
    width, height = 1280, 720
    a, b = np.radians([yaw, pitch])
    turn = np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]])
    nod = np.array([[1, 0, 0], [0, np.cos(b), -np.sin(b)], [0, np.sin(b), np.cos(b)]])
    rotation = turn @ nod
    landmarks = np.zeros((478, 2))

    def place(index, point):
        landmarks[index] = point[:2] / point[2] * width + (width / 2, height / 2)

    for iris, corners, side in ((468, (33, 133), -31.0), (473, (263, 362), 31.0)):
        center = rotation @ (side, 0, CORNER_TO_CENTER) + position
        sight = np.array([*target_mm, 0.0]) - center
        place(iris, center + EYE_RADIUS * sight / np.linalg.norm(sight))
        for corner, shift in zip(corners, (-14.0, 14.0)):
            place(corner, rotation @ (side + shift, 0, 0) + position)
    # The rest of the library's face model, seen from its eye corners.
    x, y, z = ((FACE_MODEL - FACE_MODEL[2:4].mean(axis=0)) * (-1, -1, -1)).T
    y[1] += chin_mm
    x[4:] -= np.sign(x[4:]) * chin_mm / 2
    for index, point in zip(FACE_LANDMARKS, np.column_stack([x, y, z])):
        if index not in (33, 263):
            place(index, rotation @ point + position)
    matrix = np.eye(4)
    flip = np.diag([1.0, -1.0, -1.0])
    matrix[:3, :3] = flip @ rotation @ flip
    focal = height / 2 / np.tan(np.radians(MEDIAPIPE_FIELD_OF_VIEW / 2))
    matrix[2, 3] = -position[2] / 10 * focal / width
    return measure_face(landmarks, matrix, width, height, np.zeros(2))


def test_head_pose_is_read_in_degrees_and_millimetres():
    face = looking_at((0, 100), yaw=8, pitch=-5, position=(30.0, -20.0, 600.0))
    assert (face.head_yaw, face.head_pitch) == (pytest.approx(8), pytest.approx(-5))
    assert (face.head_x, face.head_y) == (pytest.approx(30, abs=1), pytest.approx(-20, abs=1))
    assert face.head_z == pytest.approx(600)


@pytest.mark.parametrize("target", [(0, 97), (-115, 26), (115, 26), (-115, 169), (115, 169)])
@pytest.mark.parametrize(
    "head",
    [
        {},
        {"yaw": 6},
        {"yaw": -6},
        {"pitch": 6},
        {"pitch": -6},
        {"position": (25.0, 15.0, 550.0)},
        {"position": (0.0, 0.0, 480.0)},
    ],
)
def test_head_compensated_gaze_hits_the_target_whatever_the_head_does(target, head):
    x, y = head_compensated_gaze(looking_at(target, **head))
    assert (x, y) == (pytest.approx(target[0], abs=4), pytest.approx(target[1], abs=4))


def test_ignoring_the_head_would_miss_the_target():
    """The same eyes with the head pose set to zero, to show that the correction does the work."""
    face = looking_at((0, 97), pitch=6)
    _, corrected = head_compensated_gaze(face)
    _, uncorrected = head_compensated_gaze(replace(face, head_pitch=0.0, head_yaw=0.0))
    assert abs(corrected - 97) < 2 < 20 < abs(uncorrected - 97)


def library_gaze(face):
    landmarks = np.zeros((478, 2))
    landmarks[list(FACE_LANDMARKS + PUPIL_LANDMARKS)] = np.reshape(face.points_px, (8, 2))
    _, gaze = gazetimation_arrows(landmarks, 1280, 720, PoseFit.LEAST_SQUARES)
    return gaze.mean(axis=0)


# The library's fit has rare poses, such as {"pitch": -5}, where 0.2 pixels change its result a lot.
HEADS = [{}, {"yaw": 6}, {"pitch": 12}, {"yaw": -3, "pitch": 9, "position": (25.0, -15.0, 620.0)}]


@pytest.fixture(scope="module")
def mouth():
    """Learned from a person who speaks in two of nine frames, with the head turned a little."""
    targets = [(x, y) for x in (-115, 0, 115) for y in (26, 97, 169)]
    faces = [looking_at(xy, yaw=2, pitch=4, chin_mm=9 * (i > 6)) for i, xy in enumerate(targets)]
    return RestingMouth.learn(faces, (1280, 720))


@pytest.mark.parametrize("head", HEADS)
def test_fixed_mouth_gives_the_gaze_of_the_library_while_the_mouth_is_closed(mouth, head):
    face = looking_at((40, 120), **head)
    # The library rounds to whole millimetres, which are two pixels here.
    assert mouth.gaze(face) == pytest.approx(library_gaze(face), abs=2)


@pytest.mark.parametrize("head", HEADS)
def test_speaking_moves_the_gaze_of_the_library_but_not_with_a_fixed_mouth(mouth, head):
    silent, speaking = (looking_at((40, 120), chin_mm=chin, **head) for chin in (0, 6))
    assert mouth.gaze(speaking) == pytest.approx(mouth.gaze(silent), abs=1e-3)
    assert np.linalg.norm(library_gaze(speaking) - library_gaze(silent)) > 10


def test_fixed_mouth_still_follows_the_eyes(mouth):
    left, right, up, down = (
        mouth.gaze(looking_at(xy)) for xy in ((-60, 97), (60, 97), (0, 40), (0, 150))
    )
    assert right[0] - left[0] > 20 and down[1] - up[1] > 10


def test_mouth_cannot_be_learned_without_the_points_of_the_face(mouth):
    simulated = FaceMeasurement(0, 0, 0, 0, 0, 650, 0, 0, 0, 0)
    assert RestingMouth.learn([simulated] * 3, (1280, 720)) is None
    seen = [looking_at((0, 97)), simulated]
    places = RestingMouth.learn(seen, (1280, 720)).places_mm
    np.testing.assert_allclose(places, mouth.places_mm, atol=0.1)


def test_gaze_of_every_calculation_can_be_repeated_from_a_measured_face(mouth):
    face = looking_at((40, 120), yaw=3, chin_mm=4)
    pupils = np.reshape(face.points_px, (8, 2))[6:].mean(axis=0)
    face = replace(face, arrow_x=7.0, arrow_y=-3.0)
    assert repeat_gaze(face, GazeModel.ARROW) == (7, -3)
    assert repeat_gaze(face, GazeModel.GAZETIMATION) == pytest.approx(pupils + (7, -3))
    assert repeat_gaze(face, GazeModel.HEAD_COMPENSATED) == head_compensated_gaze(face)
    assert repeat_gaze(face, GazeModel.FIXED_MOUTH, mouth) == mouth.gaze(face)
    assert np.isnan(repeat_gaze(face, GazeModel.FIXED_MOUTH)).all()
    old = FaceMeasurement(0, 0, 0, 0, 0, 650, 0, 0, 7, -3)  # recorded before the points were
    assert np.isnan(repeat_gaze(old, GazeModel.GAZETIMATION)).all()


def test_extreme_eye_positions_stay_finite():
    face = FaceMeasurement(80, 80, 0, 0, 0, 500, 30, 30, 0, 0)
    assert np.isfinite(head_compensated_gaze(face)).all()


def test_each_gaze_model_returns_its_own_value(monkeypatch):
    pupils, gaze = np.array([[600.0, 300], [680, 300]]), np.array([[610.0, 340], [700, 350]])
    monkeypatch.setattr(gaze_estimation, "gazetimation_arrows", lambda *_: (pupils, gaze))
    face = FaceMeasurement(0, 0, 0, 0, 0, 600, 0, 0, 15, 45)
    monkeypatch.setattr(gaze_estimation, "measure_face", lambda *_: face)
    monkeypatch.setattr(gaze_estimation, "eye_openness", lambda _: 1.0)
    results = {}
    for model in GazeModel:
        estimator = FaceLandmarkGazeEstimator.__new__(FaceLandmarkGazeEstimator)
        estimator.min_openness, estimator.pose_fit = 0.5, PoseFit.LEAST_SQUARES
        estimator.gaze_model = model
        estimator._find_face = lambda _: (np.zeros((478, 2)), np.eye(4))
        sample = estimator.estimate(Frame(0, 1.0, np.zeros((720, 1280, 3), np.uint8)))
        assert sample.valid and sample.space is model.space
        results[model] = (sample.x, sample.y)
    assert results[GazeModel.GAZETIMATION] == results[GazeModel.FIXED_MOUTH] == (655, 345)
    assert results[GazeModel.ARROW] == (15, 45)
    assert results[GazeModel.HEAD_COMPENSATED] == (pytest.approx(0), pytest.approx(0))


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
