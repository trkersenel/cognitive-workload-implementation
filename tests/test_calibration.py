from dataclasses import replace

import numpy as np
import pytest

from src.contracts import CoordinateSpace, FaceMeasurement, GazeSample
from src.eye_tracking.calibration import (
    CalibrationError,
    CalibrationPoint,
    ScreenCalibration,
    correct_shift,
    find_calibration_objection,
    fit_calibration,
    load_calibration,
    measure_quality,
    save_calibration,
)
from src.eye_tracking.gaze_estimation import MOUTH_DEPTHS, RestingMouth
from src.eye_tracking.head_position import HeadPlace

GRID = [(x, y) for x in (0.1, 0.5, 0.9) for y in (0.1, 0.5, 0.9)]
CHECKS = [(0.3, 0.3), (0.7, 0.3), (0.7, 0.7), (0.3, 0.7)]
SCREEN_MM = (290.0, 180.0)


def camera_from_screen(xy, bend=0.0):
    """An invented eye: mirrored x axis, some rotation and optionally a curved response."""
    x, y = np.asarray(xy, dtype=float).T - 0.5
    return np.column_stack([3 - 130 * x + 4 * y + bend * x**2, -20 + 3 * x + 85 * y + bend * x * y])


def record(points, noise=0.0, samples=36, bend=0.0, seed=0):
    rng = np.random.default_rng(seed)
    return [
        CalibrationPoint(
            xy, camera_from_screen([xy], bend) + rng.normal(0, noise, (samples, 2)) * (130, 136)
        )
        for xy in points
    ]


def test_straight_response_is_mapped_exactly():
    calibration = fit_calibration(record(GRID), 15)
    np.testing.assert_allclose(calibration.to_screen(camera_from_screen(CHECKS)), CHECKS, atol=1e-6)


def test_curved_response_needs_the_quadratic_model():
    """The inverse of the invented curve is not a polynomial, so a small error has to remain."""
    calibration = fit_calibration(record(GRID, bend=60), 15)
    assert calibration.degree == 2
    error = np.abs(calibration.to_screen(camera_from_screen(CHECKS, 60)) - CHECKS).max()

    straight = np.column_stack([np.ones(9), camera_from_screen(GRID, 60)])
    weights, *_ = np.linalg.lstsq(straight, np.array(GRID), rcond=None)
    checks = np.column_stack([np.ones(4), camera_from_screen(CHECKS, 60)])
    affine_error = np.abs(checks @ weights - CHECKS).max()
    assert error < 0.02 and error < affine_error / 2


def test_quality_reports_the_noise_and_a_shift_that_was_put_in():
    calibration = fit_calibration(record(GRID), 15)
    checks = record(CHECKS, noise=0.02, samples=2000)
    quality = measure_quality(calibration, checks, 15, SCREEN_MM, 550)
    assert quality.sample_noise == pytest.approx(0.02, rel=0.05)
    assert quality.precision == pytest.approx(0.02, rel=0.05)
    assert quality.accuracy < 0.003 and quality.n_points == 4

    shifted = [replace(p, screen_xy=(p.screen_xy[0] + 0.1, p.screen_xy[1])) for p in record(CHECKS)]
    quality = measure_quality(calibration, shifted, 15, SCREEN_MM, 550)
    assert quality.accuracy_mm == pytest.approx(29, rel=0.01)
    assert quality.accuracy_deg == pytest.approx(np.degrees(np.arctan(29 / 550)), rel=0.01)


@pytest.mark.parametrize("bend", [0, 60])
def test_correction_removes_a_constant_shift_and_nothing_else(bend):
    calibration = fit_calibration(record(GRID, bend=bend), 15)
    before = calibration.to_screen(camera_from_screen(CHECKS, bend))

    def look(xy, shift=(0.04, -0.1), share=1.0):
        """The gaze lies ``shift`` away and follows only a share of each movement."""
        return camera_from_screen((np.array(xy) - 0.5) * share + 0.5 + shift)

    # With a constant shift, the errors are the same as without one.
    straight = fit_calibration(record(GRID), 15)
    point = CalibrationPoint((0.5, 0.5), look([(0.5, 0.5)] * 20))
    corrected, shift = correct_shift(straight, point, 15)
    np.testing.assert_allclose(shift, (-0.04, 0.1), atol=1e-6)
    np.testing.assert_allclose(corrected.to_screen(look(CHECKS)), CHECKS, atol=1e-6)

    # A gaze that follows half of the way still does so. Distances between points never change.
    half = corrected.to_screen(look(CHECKS, share=0.5)) - 0.5
    np.testing.assert_allclose(half, (np.array(CHECKS) - 0.5) / 2, atol=1e-6)
    moved, shift = correct_shift(calibration, point, 15)
    after = moved.to_screen(camera_from_screen(CHECKS, bend))
    np.testing.assert_allclose(after - before, np.tile(shift, (4, 1)), atol=1e-9)
    np.testing.assert_allclose(calibration.to_screen(camera_from_screen(CHECKS, bend)), before)


def test_head_that_has_not_moved_is_not_corrected():
    """No simple mapping fits a curved response exactly. This remaining error must not be spread."""
    points = record(GRID, bend=60, noise=0.01)
    calibration = fit_calibration(points, 15)
    middle = points[GRID.index((0.5, 0.5))]
    corrected, shift = correct_shift(calibration, middle, 15)
    np.testing.assert_allclose(shift, 0, atol=1e-12)
    # Later corrections still refer to the calibration, not to each other.
    moved = CalibrationPoint((0.5, 0.5), middle.camera_xy + (5, -3))
    once, _ = correct_shift(calibration, moved, 15)
    twice, shift = correct_shift(correct_shift(once, moved, 15)[0], middle, 15)
    assert np.abs(shift).max() > 0.02
    camera = camera_from_screen(CHECKS, 60)
    np.testing.assert_allclose(twice.to_screen(camera), calibration.to_screen(camera), atol=1e-12)
    # A point that the calibration did not contain has no such memory.
    other = record([(0.3, 0.3)], bend=60)[0]
    onto, _ = correct_shift(calibration, other, 15)
    np.testing.assert_allclose(onto.to_screen(other.camera_xy[:1]), [(0.3, 0.3)], atol=1e-9)


def test_correction_uses_the_median_and_needs_enough_samples():
    calibration = fit_calibration(record(GRID), 15)
    xy = np.vstack([camera_from_screen([(0.5, 0.4)] * 20), camera_from_screen([(0.9, 0.9)] * 5)])
    _, shift = correct_shift(calibration, CalibrationPoint((0.5, 0.5), xy), 15)
    np.testing.assert_allclose(shift, (0, 0.1), atol=1e-6)
    with pytest.raises(CalibrationError, match="not seen long enough"):
        correct_shift(calibration, CalibrationPoint((0.5, 0.5), xy[:14]), 15)


def test_only_an_inaccurate_calibration_is_objected_to():
    calibration = fit_calibration(record(GRID), 15)
    good = measure_quality(calibration, record(CHECKS), 15, SCREEN_MM, 550)
    assert find_calibration_objection(good, 3.0) == ""
    poor = replace(good, accuracy_deg=6.0)
    assert "6.0 degrees" in find_calibration_objection(poor, 3.0)


def test_slow_drift_counts_as_spread_but_not_as_sample_noise():
    calibration = fit_calibration(record(GRID), 15)
    drift = np.linspace(-0.05, 0.05, 36)[:, None] * (1, 0)
    checks = [CalibrationPoint(xy, camera_from_screen(np.array(xy) + drift)) for xy in CHECKS]
    quality = measure_quality(calibration, checks, 15, SCREEN_MM, 550)
    assert quality.precision > 0.015
    assert quality.sample_noise < 0.001


def test_points_with_few_samples_are_ignored_and_too_few_points_are_an_error():
    points = record(GRID)
    points[0] = replace(points[0], camera_xy=np.full((3, 2), 999.0))
    calibration = fit_calibration(points, 15)
    np.testing.assert_allclose(calibration.to_screen(camera_from_screen(CHECKS)), CHECKS, atol=1e-6)
    with pytest.raises(CalibrationError, match="too few"):
        fit_calibration(points[:5], 15)
    with pytest.raises(CalibrationError, match="No validation point"):
        measure_quality(calibration, points[:1], 15, SCREEN_MM, 550)


def test_gaze_that_never_moves_is_rejected():
    still = [CalibrationPoint(xy, np.ones((20, 2))) for xy in GRID]
    with pytest.raises(CalibrationError, match="did not move"):
        fit_calibration(still, 15)


def test_transform_changes_the_space_and_keeps_lost_samples_lost():
    calibration = fit_calibration(record(GRID), 15)
    x, y = camera_from_screen([(0.25, 0.75)])[0]
    sample = GazeSample(3, 1.5, x, y, CoordinateSpace.CAMERA_PX, 0.8, True)
    result = calibration.transform(sample)
    assert (result.x, result.y) == (pytest.approx(0.25), pytest.approx(0.75))
    assert result.space is CoordinateSpace.NORMALIZED
    assert (result.frame_id, result.timestamp_s, result.confidence) == (3, 1.5, 0.8)

    lost = calibration.transform(GazeSample.lost(4, 2.0, CoordinateSpace.CAMERA_PX))
    assert not lost.valid and np.isnan(lost.x)
    with pytest.raises(ValueError, match="uncalibrated"):
        calibration.transform(result)  # already on the screen


def test_calibration_with_a_mouth_computes_the_gaze_from_the_face(tmp_path):
    calibration = fit_calibration(record(GRID), 15)
    places = np.column_stack([(0, 37, -37), (-120, -80, -80), MOUTH_DEPTHS])
    calibration.mouth = RestingMouth(places, (1280, 720))
    points = np.array([(640, 380), (640, 0), (725, 325), (555, 325), (0, 0), (0, 0), (580, 325), (700, 325)])
    face = FaceMeasurement(0, 0, 0, 0, -20, 650, 0, 0, 0, 0, 0, tuple(points.ravel().astype(float)))
    sample = GazeSample(0, 0.0, 999.0, 999.0, CoordinateSpace.CAMERA_PX, 1.0, True)
    expected = calibration.to_screen([calibration.mouth.gaze(face)])[0]

    path, head = tmp_path / "calibration.json", HeadPlace(0, 0, 650, 0, 0)
    quality = measure_quality(calibration, record(CHECKS, noise=0.01), 15, SCREEN_MM, 550)
    save_calibration(path, calibration, quality, head, {})
    for used in (calibration, load_calibration(path, {})[0]):
        result = used.transform(sample, face)
        assert (result.x, result.y) == pytest.approx(tuple(expected))
        assert not used.transform(GazeSample.lost(1, 1.0, CoordinateSpace.CAMERA_PX)).valid


def test_uncalibrated_mapping_cannot_be_used():
    with pytest.raises(RuntimeError, match="Calibrate"):
        ScreenCalibration().to_screen(np.zeros((1, 2)))


def test_saved_calibration_is_restored_only_for_the_same_setup(tmp_path):
    path = tmp_path / "calibration.json"
    calibration = fit_calibration(record(GRID, noise=0.01, bend=60), 15)
    quality = measure_quality(calibration, record(CHECKS, noise=0.01), 15, SCREEN_MM, 550)
    head = HeadPlace(1.0, 2.0, 600.0, 3.0, 4.0)
    save_calibration(path, calibration, quality, head, {"source": "webcam"})
    restored, same_quality, same_head = load_calibration(path, {"source": "webcam"})
    points = camera_from_screen(CHECKS)
    np.testing.assert_array_equal(restored.to_screen(points), calibration.to_screen(points))
    assert same_quality == quality and same_head == head
    with pytest.raises(CalibrationError, match="another camera"):
        load_calibration(path, {"source": "simulated"})
    path.write_text("{}")
    with pytest.raises(CalibrationError, match="not a valid"):
        load_calibration(path, {"source": "webcam"})
    with pytest.raises(CalibrationError, match="No saved"):
        load_calibration(tmp_path / "none.json", {})
