"""Checks on the real recordings. Skipped until ``python3.13 -m src.main download`` has run."""

import numpy as np
import pytest

from src.config import PROJECT_ROOT, load_config
from src.contracts import WorkloadLevel
from src.data.loader import load_dataset, read_recording_order
from src.data.preprocessing import preprocess, read_variant
from src.evaluation.experiments import Protocol, run_experiment
from src.evaluation.report import PUBLISHED_TABLE_1

CONFIG = load_config()
RAW_DIR = PROJECT_ROOT / CONFIG.get("paths.raw_data")

pytestmark = pytest.mark.skipif(not (RAW_DIR / "data").exists(), reason="dataset not downloaded")


@pytest.fixture(scope="module", params=["as_published", "controlled"])
def variant(request):
    return read_variant(request.param, CONFIG)


@pytest.fixture(scope="module")
def trials(variant):
    return preprocess(load_dataset(RAW_DIR, CONFIG, variant.clock), variant)


def test_dataset_has_the_papers_design(trials):
    assert len(trials) == CONFIG.get("dataset.expected_trials")
    assert sum(t.workload is WorkloadLevel.LOW for t in trials) == 51
    keys = {(t.participant_id, t.trajectory, t.speed, t.n_back) for t in trials}
    assert len(keys) == len(trials)
    assert not {9, 11, 17} & {t.participant_id for t in trials}


def test_low_workload_was_always_recorded_first():
    """Supports the claim in docs/results.md about the order of the trials."""
    order = read_recording_order(RAW_DIR, CONFIG)
    sessions = order.groupby(["participant", "trajectory"])["position"]
    assert len(sessions) == 51
    assert all(sorted(positions) == list(range(1, 8)) for _, positions in sessions)
    assert (order.loc[order["n_back"] == 0, "position"] == 1).all()


def test_every_trial_is_complete_and_finite(trials, variant):
    expected = CONFIG.get("dataset.samples_per_trial") - 250 * int(variant.discard_ending_s)
    assert {len(t.gaze) for t in trials} == {expected}
    assert all(np.isfinite(t.gaze.xy).all() and np.isfinite(t.target_xy).all() for t in trials)


def test_gaze_follows_the_target(trials):
    """Fails if columns, units or the assignment of targets were wrong."""
    distance = [np.median(np.linalg.norm(t.gaze.xy - t.target_xy, axis=1)) for t in trials]
    assert np.median(distance) < 150
    shuffled = [
        np.median(np.linalg.norm(a.gaze.xy - b.target_xy, axis=1))
        for a, b in zip(trials, trials[7:])
    ]
    assert np.median(shuffled) > 2 * np.median(distance)


@pytest.mark.parametrize("name", ["kosch", "kalman", "bspline", "bspline_adaptive"])
def test_pipeline_predicts_every_trial_once(name, trials):
    config = CONFIG.with_value("evaluation.protocols", [Protocol.ALL_TRIALS.value])
    result = run_experiment(name, trials, config)[0]
    assert len(result.predictions) == len(trials)
    assert np.isfinite(result.predictions["score"]).all()
    assert len(result.per_participant) == 17
    # 24 s of gaze. Anything close to real time would point to a performance bug.
    assert result.predictions["inference_ms"].median() < 200


def test_kosch_model_reproduces_table_1():
    variant = read_variant("as_published", CONFIG)
    trials = preprocess(load_dataset(RAW_DIR, CONFIG, variant.clock), variant)
    config = CONFIG.with_value("evaluation.protocols", [Protocol.PER_CONDITION.value])
    results = {r.condition: r.fold_mean for r in run_experiment("kosch", trials, config)}
    for condition, published in PUBLISHED_TABLE_1.items():
        # One trial is 1.5% of a condition. This allows for about three.
        assert results[condition].accuracy == pytest.approx(published[0], abs=0.045), condition
