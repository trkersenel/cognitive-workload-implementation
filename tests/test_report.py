import re

import numpy as np
import pandas as pd
import pytest

from src.evaluation.experiments import (
    Protocol,
    load_results,
    run_models,
    save_results,
)
from src.evaluation.metrics import Confusion, metrics_from_confusion
from src.evaluation.report import (
    PUBLISHED_TABLE_2,
    build_report,
    markdown_table,
    mcc_interval,
)
from src.models import ESTIMATORS
from src.visualization.figures import FIGURES, save_figures


@pytest.fixture(scope="module")
def results():
    from src.config import load_config
    from tests.conftest import build_trials

    # SMOTE needs six low workload trials in every training fold.
    return run_models(list(ESTIMATORS), build_trials(participants=8), load_config())


def test_all_models_run_and_splines_run_with_both_kinds_of_thresholds(results):
    assert list(dict.fromkeys(r.estimator for r in results)) == [
        "kosch",
        "kalman",
        "bspline",
        "bspline_trained",
        "bspline_adaptive",
        "bspline_adaptive_trained",
    ]
    assert len(results) == 6 * 7
    trained = [r for r in results if r.estimator == "bspline_trained"]
    published = [r for r in results if r.estimator == "bspline"]
    assert trained[0].config_sha256 != published[0].config_sha256


def test_saved_results_can_be_read_back(results, tmp_path):
    save_results(results, tmp_path)
    loaded = load_results(tmp_path)
    assert len(loaded) == len(results)
    for before, after in zip(results, loaded):
        assert (after.estimator, after.protocol, after.condition) == (
            before.estimator,
            before.protocol,
            before.condition,
        )
        assert after.confusion == before.confusion
        assert after.fold_mean == before.fold_mean


def test_report_contains_paper_and_own_scores(results):
    text = build_report({"as_published": results}, None)
    assert "| **Kosch** | paper | 0.82 | 0.90 | 0.90 | 0.90 | 0.26 |" in text
    own = next(r for r in results if r.estimator == "kosch" and r.protocol is Protocol.ALL_TRIALS)
    assert f"| Kosch | mean of folds | {own.fold_mean.accuracy:.2f} |" in text
    for table in re.findall(r"(?:^\|.*\n)+", text, flags=re.M):
        assert len({line.count("|") for line in table.splitlines()}) == 1


def test_published_scores_match_one_confusion_matrix_of_the_dataset():
    """Supports the claim in docs/paper_analysis.md that Table 2 covers all 357 trials."""
    for published in PUBLISHED_TABLE_2.values():
        best = min(
            max(abs(a - b) for a, b in zip(vars(metrics).values(), published))
            for tp in range(307)
            for fp in range(52)
            for metrics in [metrics_from_confusion(Confusion(51 - fp, fp, 306 - tp, tp))]
        )
        assert best < 0.01


def test_interval_contains_the_mean(results):
    result = results[-1]
    low, high = mcc_interval(result)
    assert low <= result.fold_mean.mcc <= high


def test_markdown_table():
    assert markdown_table(("a", "b"), [(1, 0.5)]) == "| a | b |\n|---|---|\n| 1 | 0.50 |\n"


def test_figures_are_written(results, tmp_path):
    paths = save_figures({"as_published": results, "controlled": results}, tmp_path)
    assert [p.stem for p in paths] == list(FIGURES)
    assert all(p.stat().st_size > 5000 for p in paths)


def test_diagnostics_are_part_of_the_report(results):
    scores = {name: 0.5 for name in ("accuracy", "precision", "recall", "f1", "mcc")}
    base = {"variant": "as_published", "estimator": "kosch", **scores}
    table = pd.DataFrame(
        [
            {"question": "artifacts", "change": "none", "condition": "all", **base},
            {"question": "speed", "change": "low", "condition": "circular-fast", **base},
            {"question": "sensitivity", "change": "none", "condition": "all", **base},
            {"question": "sensitivity", "change": "none", "condition": "circular-slow", **base},
            {"question": "rule", "change": "last second lost", **scores},
        ]
    )
    text = build_report({"as_published": results}, table)
    difference = np.abs(np.array([0.74, 0.85, 0.75, 0.77, 0.44]) - 0.5).mean()
    assert f"| none | {difference:.3f} |" in text
