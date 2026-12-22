import re

import pytest

from src.config import (
    PROJECT_ROOT,
    SECTIONS,
    Config,
    ConfigError,
    UnresolvedParameterError,
    load_config,
)
from src.contracts import TrajectoryType


def test_moving_average_is_one_second_of_dataset_samples(config):
    window = config.get("preprocessing.moving_average_window_s")
    assert window * config.get("dataset.sampling_rate_hz") == 250


def test_adaptive_thresholds_cover_every_trajectory(config):
    thresholds = config.get("bspline.adaptive.thresholds")
    assert set(thresholds) == {trajectory.value for trajectory in TrajectoryType}


def test_null_parameter_cannot_be_read(config):
    with pytest.raises(UnresolvedParameterError, match="kalman.process_noise"):
        config.get("kalman.process_noise")


@pytest.mark.parametrize("key", ["kalman.typo", "typo", "random_seed.typo"])
def test_unknown_key_is_reported(config, key):
    with pytest.raises(ConfigError, match="Unknown"):
        config.get(key)


def test_false_and_zero_are_valid_values():
    values = {name: {} for name in SECTIONS} | {"kosch": {"standardize": False, "svm_c": 0}}
    config = Config(values)
    assert config.get("kosch.standardize") is False
    assert config.unresolved() == []


def test_every_unresolved_parameter_is_documented(config):
    text = (PROJECT_ROOT / "docs" / "paper_analysis.md").read_text(encoding="utf-8")
    documented = set(re.findall(r"`([a-z_]+(?:\.[a-z_*]+)+)`", text))
    missing = [
        key
        for key in config.unresolved()
        if key not in documented and f"{key.split('.')[0]}.*" not in documented
    ]
    assert missing == []


@pytest.mark.parametrize("content", ["- a list", "paths: {}", "a: [unclosed"])
def test_malformed_file_is_rejected(tmp_path, content):
    path = tmp_path / "config.yaml"
    path.write_text(content)
    with pytest.raises(ConfigError):
        load_config(path)


def test_missing_file_is_rejected(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "none.yaml")
