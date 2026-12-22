from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from src.config import ConfigError
from src.contracts import GazeSegment, TargetSpeed, WorkloadLevel
from src.data.loader import Clock
from src.data.preprocessing import read_variant
from src.evaluation import diagnostics
from src.evaluation.diagnostics import (
    Check,
    perfect_pursuit,
    planned_checks,
    run_check,
    signal_loss_rule,
    speed_instead_of_workload,
)


def with_loss(trial, rows):
    xy = trial.gaze.xy.copy()
    xy[rows] = np.nan
    return replace(trial, gaze=GazeSegment(trial.gaze.timestamps_s, xy, trial.gaze.space))


def test_perfect_pursuit_keeps_only_the_signal_loss(make_trials):
    trial = with_loss(make_trials(1)[0], slice(100, 120))
    perfect = perfect_pursuit([trial])[0]
    lost = np.isnan(perfect.gaze.xy).any(axis=1)
    assert list(np.flatnonzero(lost)) == list(range(100, 120))
    np.testing.assert_array_equal(perfect.gaze.xy[~lost], trial.target_xy[~lost])


def test_speed_control_has_a_secondary_task_in_both_classes(make_trials):
    trials = make_trials(participants=2)
    control = speed_instead_of_workload(trials, n_back=2)
    low = [t for t in control if t.workload is WorkloadLevel.LOW]
    high = [t for t in control if t.workload is WorkloadLevel.HIGH]
    originals = {id(t.gaze): t.n_back for t in trials}
    assert {originals[id(t.gaze)] for t in low} == {2}
    assert {t.speed for t in low} == {TargetSpeed.SLOW}
    assert {t.speed for t in high} == {TargetSpeed.FAST}
    assert (len(low), len(high)) == (2 * 3, 2 * 9)
    with pytest.raises(ValueError):
        speed_instead_of_workload(trials, n_back=0)


def test_signal_loss_rule_only_looks_at_the_last_second(make_trials):
    trials = make_trials(participants=1)
    end_lost = [with_loss(t, slice(-200, None)) if t.n_back else t for t in trials]
    assert signal_loss_rule(end_lost).mcc == 1
    middle_lost = [with_loss(t, slice(300, 600)) if t.n_back else t for t in trials]
    assert signal_loss_rule(middle_lost).recall == 0


def test_every_planned_change_exists_in_the_configuration(config):
    checks = planned_checks()
    assert len({(c.question, c.change, c.variant, c.models) for c in checks}) == len(checks)
    for check in checks:
        replace(read_variant(check.variant, config), **check.variant_changes)
        for key, value in check.config_changes.items():
            unchanged = config.get(key) == value and check.question == "sensitivity"
            assert not unchanged, f"{key} = {value} is the default"
    with pytest.raises(ConfigError):
        config.with_value("kalman.typo", 1)


def test_checks_run_on_the_changed_data(config, make_trials, monkeypatch):
    trials = make_trials(participants=3, n_samples=1500)
    requested = []

    def loaded(raw_dir, clock):
        requested.append(clock)
        return trials

    monkeypatch.setattr(diagnostics, "_loaded", loaded)
    check = Check(
        "speed",
        "low class = slow 1-back",
        "as_published",
        ("kosch",),
        {"clock": Clock.TIMESTAMPS},
        control="speed_1",
    )
    rows = run_check(check, Path("unused"), config)
    assert requested == [Clock.TIMESTAMPS]
    assert {row["condition"] for row in rows} == {
        "circular-fast",
        "rectangular-fast",
        "sinusoidal-fast",
    }
    assert all(np.isfinite(row["mcc"]) for row in rows)
