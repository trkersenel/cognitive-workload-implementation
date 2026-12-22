import numpy as np
import pytest

from src.features.gaze_features import euclidean_distance, moving_average, summary_statistics


def test_euclidean_distance():
    gaze = np.array([[3.0, 4.0], [1.0, 1.0]])
    np.testing.assert_allclose(euclidean_distance(gaze, np.zeros((2, 2))), [5, np.sqrt(2)])
    with pytest.raises(ValueError):
        euclidean_distance(gaze, np.zeros((3, 2)))


def test_moving_average_keeps_the_length_and_matches_a_direct_computation():
    signal = np.random.default_rng(0).random(6000)
    smooth = moving_average(signal, window=250)
    assert len(smooth) == 6000
    assert smooth[0] == pytest.approx(signal[0])
    assert smooth[100] == pytest.approx(signal[:101].mean())
    assert smooth[3000] == pytest.approx(signal[2751:3001].mean())


def test_moving_average_only_uses_the_past():
    signal = np.zeros(20)
    signal[10] = 1
    smooth = moving_average(signal, window=5)
    np.testing.assert_allclose(smooth[10:15], 0.2)
    assert smooth[:10].max() == 0 and np.allclose(smooth[15:], 0)


@pytest.mark.parametrize("window", [4, 5, 250])
def test_other_edge_rules_match_numpy(window):
    signal = np.random.default_rng(1).random(600)
    kernel = np.ones(window) / window
    for edges, mode in (("zero_padded", "same"), ("drop", "valid")):
        smooth = moving_average(signal, window, edges=edges)
        np.testing.assert_allclose(smooth, np.convolve(signal, kernel, mode), atol=1e-12)


def test_moving_average_stride_and_limits():
    np.testing.assert_allclose(moving_average(np.arange(6.0), window=2, stride=2), [0, 1.5, 3.5])
    np.testing.assert_allclose(moving_average(np.ones(3), window=10), 1)
    with pytest.raises(ValueError):
        moving_average(np.ones(3), window=0)
    with pytest.raises(ValueError, match="edge"):
        moving_average(np.ones(3), window=2, edges="mirror")
    with pytest.raises(ValueError, match="NaN"):
        moving_average(np.array([1.0, np.nan]), window=2)


def test_summary_statistics_come_in_the_requested_order():
    signal = np.arange(5.0)
    np.testing.assert_allclose(
        summary_statistics(signal, ["iqr", "mean", "std"]), [2, 2, np.sqrt(2)]
    )
    with pytest.raises(ValueError, match="kurtosis"):
        summary_statistics(signal, ["kurtosis"])
