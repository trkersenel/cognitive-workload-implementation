import time

import numpy as np
import pytest
from sklearn.metrics import matthews_corrcoef

from src.contracts import CoordinateSpace, GazeSegment, WorkloadLevel
from src.features.trajectory_features import axis_correlation, split_into_segments
from src.models.bspline import (
    AdaptiveBSplineEstimator,
    BSplineEstimator,
    fit_bspline,
    spline_deviation,
)
from src.models.classifier import (
    classify_by_threshold,
    fit_threshold,
    select_adaptive_threshold,
    shape_from_correlation,
)

LOW, HIGH = WorkloadLevel.LOW, WorkloadLevel.HIGH


def segment(xy, rate=250):
    xy = np.asarray(xy, float)
    return GazeSegment(np.arange(len(xy)) / rate, xy, CoordinateSpace.NORMALIZED)


# --- segments and correlation ---


@pytest.mark.parametrize("n, seconds, expected", [(6000, 1.0, 24), (5500, 1.0, 22), (6000, 0.5, 48)])
def test_segments_have_equal_length_and_do_not_overlap(n, seconds, expected):
    pieces = split_into_segments(segment(np.random.default_rng(0).random((n, 2))), seconds)
    assert [len(p) for p in pieces] == [round(250 * seconds)] * expected
    times = np.concatenate([p.timestamps_s for p in pieces])
    assert len(np.unique(times)) == n


def test_incomplete_segment_is_dropped():
    assert len(split_into_segments(segment(np.zeros((620, 2))), 1.0)) == 2
    assert split_into_segments(segment(np.zeros((100, 2))), 1.0) == []
    with pytest.raises(ValueError):
        split_into_segments(segment(np.zeros((100, 2))), 0)


def test_axis_correlation():
    t = np.linspace(0, 1, 50)
    assert axis_correlation(np.column_stack([t, 2 * t])) == pytest.approx(1)
    assert axis_correlation(np.column_stack([t, 5 - t])) == pytest.approx(-1)
    noisy = np.random.default_rng(0).random((50, 2))
    assert axis_correlation(noisy) == pytest.approx(np.corrcoef(noisy.T)[0, 1])


def test_correlation_of_a_straight_horizontal_edge_is_zero_not_nan():
    assert axis_correlation(np.column_stack([np.linspace(0, 1, 50), np.full(50, 0.3)])) == 0
    assert axis_correlation(np.full((50, 2), 0.1)) == 0


# --- spline ---


def test_cubic_curves_are_reproduced_exactly():
    t = np.arange(250) / 250
    xy = np.column_stack([1 + 2 * t - 3 * t**2 + t**3, 4 * t**3 - t])
    np.testing.assert_allclose(fit_bspline(segment(xy), 3, 4), xy, atol=1e-10)


def test_axes_are_fitted_independently():
    rng = np.random.default_rng(0)
    x, y, other = rng.random((3, 250))
    first = fit_bspline(segment(np.column_stack([x, y])), 3, 4)
    second = fit_bspline(segment(np.column_stack([x, other])), 3, 4)
    np.testing.assert_allclose(first[:, 0], second[:, 0])


def test_smooth_pursuit_fits_better_than_saccades(circle_gaze):
    smooth = spline_deviation(circle_gaze, fit_bspline(circle_gaze, 3, 4))
    xy = circle_gaze.xy.copy()
    xy[120:] += 0.15
    jump = segment(xy)
    assert smooth < 1e-3 < 10 * smooth < spline_deviation(jump, fit_bspline(jump, 3, 4))


def test_deviation_is_the_mean_distance():
    gaze = segment(np.zeros((10, 2)))
    assert spline_deviation(gaze, np.tile([0.3, 0.4], (10, 1))) == pytest.approx(0.5)


def test_bad_segments_are_rejected():
    with pytest.raises(ValueError, match="too few"):
        fit_bspline(segment(np.zeros((8, 2))), 3, 4)
    with pytest.raises(ValueError, match="NaN"):
        fit_bspline(segment(np.full((250, 2), np.nan)), 3, 4)


def test_large_coordinates_stay_numerically_stable():
    t = np.arange(250) / 250
    xy = 1e6 + 1e5 * np.column_stack([t, t**2])
    shifted = GazeSegment(1e6 + t, xy, CoordinateSpace.NORMALIZED)
    np.testing.assert_allclose(fit_bspline(shifted, 3, 4), xy, rtol=1e-9)


# --- thresholds ---


@pytest.mark.parametrize(
    "r, shape, threshold",
    [
        (0.81, "circular", 0.0203),
        (1.0, "circular", 0.0203),
        (0.8, "sinusoidal", 0.0252),
        (0.6, "sinusoidal", 0.0252),
        (0.59, "rectangular", 0.0272),
        (-1.0, "rectangular", 0.0272),
    ],
)
def test_adaptive_rule_of_the_paper(config, r, shape, threshold):
    ranges = config.get("bspline.adaptive.correlation_ranges")
    assert shape_from_correlation(r, ranges) == shape
    thresholds = config.get("bspline.adaptive.thresholds")
    assert select_adaptive_threshold(r, thresholds, ranges) == threshold


def test_deviation_above_the_threshold_is_high():
    assert classify_by_threshold(0.03, 0.02) is HIGH
    assert classify_by_threshold(0.02, 0.02) is LOW


def test_fitted_threshold_has_the_best_mcc_of_all_candidates():
    rng = np.random.default_rng(0)
    labels = (rng.random(150) < 0.85).astype(int)
    deviations = np.round(rng.normal(0.02 + 0.01 * labels, 0.01), 3)
    threshold = fit_threshold(deviations, labels)
    reached = matthews_corrcoef(labels, deviations > threshold)
    candidates = np.unique(deviations) + 5e-4
    best = max(matthews_corrcoef(labels, deviations > c) for c in candidates[:-1])
    assert reached == pytest.approx(best)


def test_threshold_cannot_be_fitted_without_information():
    with pytest.raises(ValueError, match="both"):
        fit_threshold(np.array([1.0, 2.0]), np.array([1, 1]))
    with pytest.raises(ValueError, match="equal"):
        fit_threshold(np.array([1.0, 1.0]), np.array([0, 1]))


# --- estimators ---


def features(*rows):
    return np.array(rows, dtype=float)


def test_majority_of_segments_decides_and_a_tie_is_low(config):
    model = BSplineEstimator(config)
    high, low = (0.05, 0.0), (0.001, 0.0)
    assert model.predict_features(features(high, high, low)).level is HIGH
    assert model.predict_features(features(high, low)).level is LOW
    assert model.predict_features(features(high, low)).score == 0


def test_mean_deviation_lets_one_large_segment_decide(config):
    rows = features((0.2, 0.0), (0.001, 0.0), (0.001, 0.0))
    assert BSplineEstimator(config).predict_features(rows).level is LOW
    mean = config.with_value("bspline.trial_aggregation", "mean_deviation")
    assert BSplineEstimator(mean).predict_features(rows).level is HIGH
    with pytest.raises(ValueError, match="aggregation"):
        unknown = config.with_value("bspline.trial_aggregation", "max")
        BSplineEstimator(unknown).predict_features(rows)


def test_adaptive_model_uses_the_threshold_of_the_shape(config):
    between = 0.0225  # above the circular threshold, below the others
    assert AdaptiveBSplineEstimator(config).predict_features(features((between, 0.9))).level is HIGH
    assert AdaptiveBSplineEstimator(config).predict_features(features((between, 0.0))).level is LOW
    assert BSplineEstimator(config).predict_features(features((between, 0.9))).level is LOW


def test_absolute_correlation_is_an_option(config):
    row = features((0.0225, -0.9))
    assert AdaptiveBSplineEstimator(config).predict_features(row).level is LOW
    absolute = config.with_value("bspline.adaptive.absolute_correlation", True)
    assert AdaptiveBSplineEstimator(absolute).predict_features(row).level is HIGH


@pytest.mark.parametrize("cls", [BSplineEstimator, AdaptiveBSplineEstimator])
def test_published_thresholds_ignore_the_training_data(cls, config):
    model = cls(config)
    row = features((0.0225, 0.9))
    before = model.predict_features(row)
    model.fit_features([features((1.0, 0.9)), features((2.0, 0.9))], [LOW, HIGH])
    assert model.predict_features(row) == before


@pytest.mark.parametrize("cls", [BSplineEstimator, AdaptiveBSplineEstimator])
def test_training_thresholds_come_from_the_training_data(cls, config):
    model = cls(config.with_value("bspline.threshold_source", "training"))
    model.fit_features([features((1.0, 0.9)), features((2.0, 0.9))], [LOW, HIGH])
    assert model.predict_features(features((1.4, 0.9))).level is LOW
    assert model.predict_features(features((1.6, 0.9))).level is HIGH
    # No training segment had this shape, so the common threshold applies.
    assert model.predict_features(features((1.6, 0.0))).level is HIGH


@pytest.mark.parametrize("cls", [BSplineEstimator, AdaptiveBSplineEstimator])
def test_model_separates_smooth_from_irregular_gaze(cls, config, make_trials):
    trials = make_trials(participants=2)
    model = cls(config.with_value("bspline.threshold_source", "training"))
    model.fit([t for t in trials if t.participant_id == 1])
    test = [t for t in trials if t.participant_id == 2]
    assert [model.predict(t.gaze, t.target_xy).level for t in test] == [t.workload for t in test]


def test_recording_shorter_than_a_segment_is_rejected(config):
    with pytest.raises(ValueError, match="shorter"):
        BSplineEstimator(config.with_value("bspline.normalization", "screen")).predict(
            segment(np.random.default_rng(0).random((100, 2)))
        )


def test_one_segment_is_processed_faster_than_real_time(config):
    model = AdaptiveBSplineEstimator(config.with_value("bspline.normalization", "screen"))
    gaze = segment(np.random.default_rng(0).random((250, 2)))
    start = time.perf_counter()
    for _ in range(50):
        model.predict(gaze)
    assert (time.perf_counter() - start) / 50 < 0.1
