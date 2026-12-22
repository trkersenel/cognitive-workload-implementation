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
from src.evaluation.experiments import Protocol


def test_moving_average_is_one_second_of_dataset_samples(config):
    window = config.get("preprocessing.moving_average_window_s")
    assert window * config.get("dataset.sampling_rate_hz") == 250


def test_adaptive_thresholds_cover_every_trajectory(config):
    thresholds = config.get("bspline.adaptive.thresholds")
    assert set(thresholds) == {trajectory.value for trajectory in TrajectoryType}


def test_correlation_ranges_cover_every_value_once(config):
    ranges = config.get("bspline.adaptive.correlation_ranges")
    assert set(ranges) == set(config.get("bspline.adaptive.thresholds"))
    ordered = sorted(ranges.values())
    assert ordered[0][0] == -1.0 and ordered[-1][1] == 1.0
    assert all(left[1] == right[0] for left, right in zip(ordered, ordered[1:]))


def test_expected_trials_match_the_design(config):
    participants = 20 - len(config.get("dataset.excluded_participants"))
    trials_per_participant = 3 * (1 + 3 * 2)
    assert participants * trials_per_participant == config.get("dataset.expected_trials")


def test_protocols_are_known(config):
    assert config.get("evaluation.protocols") == [protocol.value for protocol in Protocol]


def test_null_parameter_cannot_be_read(config):
    changed = config.with_value("realtime.window_s", None)
    assert changed.unresolved() == ["realtime.window_s"]
    with pytest.raises(UnresolvedParameterError, match="realtime.window_s"):
        changed.get("realtime.window_s")


def test_changing_a_value_returns_a_copy_with_its_own_hash(config):
    changed = config.with_value("kosch.svm_c", 7)
    assert changed.get("kosch.svm_c") == 7
    assert config.get("kosch.svm_c") != 7
    assert changed.sha256() != config.sha256() == load_config().sha256()
    with pytest.raises(ConfigError, match="Unknown"):
        config.with_value("kosch.typo", 1)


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
