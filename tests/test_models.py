import pytest

from src.models import ESTIMATORS, create_estimator


def test_the_four_models_of_the_paper_are_registered():
    assert list(ESTIMATORS) == ["kosch", "kalman", "bspline", "bspline_adaptive"]


def test_only_the_baseline_needs_the_target():
    assert [name for name, cls in ESTIMATORS.items() if cls.requires_target] == ["kosch"]


def test_unknown_model_is_rejected(config):
    with pytest.raises(ValueError, match="Unknown model"):
        create_estimator("lstm", config)
