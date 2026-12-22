import pytest

from src.models import ESTIMATORS, create_estimator
from src.realtime import WorkloadMonitor


def test_the_four_models_of_the_paper_are_registered():
    assert list(ESTIMATORS) == ["kosch", "kalman", "bspline", "bspline_adaptive"]


def test_only_the_baseline_needs_the_target():
    assert [name for name, cls in ESTIMATORS.items() if cls.requires_target] == ["kosch"]


def test_unknown_model_is_rejected(config):
    with pytest.raises(ValueError, match="Unknown model"):
        create_estimator("lstm", config)


@pytest.mark.parametrize("name", ESTIMATORS)
def test_models_do_not_return_results_before_phase_2(name, config, circle_gaze):
    """Replace with behavioural tests as each model is implemented."""
    estimator = create_estimator(name, config)
    with pytest.raises(NotImplementedError):
        estimator.fit([])
    with pytest.raises(NotImplementedError):
        estimator.predict(circle_gaze, circle_gaze.xy)


def test_monitor_rejects_a_model_that_needs_the_target(config):
    with pytest.raises(ValueError, match="target position"):
        WorkloadMonitor(create_estimator("kosch", config), config)


@pytest.mark.parametrize("name", ["kalman", "bspline", "bspline_adaptive"])
def test_monitor_accepts_target_free_models(name, config):
    assert WorkloadMonitor(create_estimator(name, config), config).estimator.name == name
