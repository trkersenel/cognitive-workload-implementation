import numpy as np
import pytest
from sklearn import metrics as sk

from src.evaluation.cross_validation import leave_one_participant_out
from src.evaluation.metrics import (
    Confusion,
    average,
    compute_metrics,
    count_confusion,
    majority_baseline,
    mean_interval,
    metrics_from_confusion,
)


def test_metrics_agree_with_scikit_learn():
    rng = np.random.default_rng(0)
    y_true = rng.integers(0, 2, 200)
    y_pred = np.where(rng.random(200) < 0.7, y_true, 1 - y_true)
    result = compute_metrics(y_true, y_pred)
    assert result.accuracy == pytest.approx(sk.accuracy_score(y_true, y_pred))
    assert result.precision == pytest.approx(sk.precision_score(y_true, y_pred))
    assert result.recall == pytest.approx(sk.recall_score(y_true, y_pred))
    assert result.f1 == pytest.approx(sk.f1_score(y_true, y_pred))
    assert result.mcc == pytest.approx(sk.matthews_corrcoef(y_true, y_pred))
    assert result.balanced_accuracy == pytest.approx(sk.balanced_accuracy_score(y_true, y_pred))


def test_high_workload_is_the_positive_class():
    assert count_confusion([0, 0, 1, 1, 1], [0, 1, 0, 1, 1]) == Confusion(tn=1, fp=1, fn=1, tp=2)


def test_majority_baseline_on_the_papers_class_balance():
    result = majority_baseline([0] * 51 + [1] * 306)
    assert result.accuracy == pytest.approx(0.857, abs=1e-3)
    assert result.f1 == pytest.approx(0.923, abs=1e-3)
    assert result.mcc == 0
    assert result.balanced_accuracy == 0.5


@pytest.mark.parametrize("y_true, y_pred", [([1, 1], [1, 1]), ([0, 0], [1, 1]), ([0, 1], [1, 1])])
def test_degenerate_predictions_give_finite_scores(y_true, y_pred):
    assert all(np.isfinite(list(vars(compute_metrics(y_true, y_pred)).values())))


def test_mismatched_or_empty_input_is_rejected():
    with pytest.raises(ValueError):
        compute_metrics([1, 0], [1])
    with pytest.raises(ValueError):
        compute_metrics([], [])
    with pytest.raises(ValueError):
        average([])


def test_average_is_taken_per_score():
    perfect = metrics_from_confusion(Confusion(1, 0, 0, 1))
    wrong = metrics_from_confusion(Confusion(0, 1, 1, 0))
    assert average([perfect, wrong]).accuracy == 0.5
    assert average([perfect, wrong]).mcc == 0


def test_interval_of_a_mean_over_people():
    # t(0.975, 4) = 2.7764, standard error = sqrt(2.5 / 5)
    low, high = mean_interval(np.array([1.0, 2, 3, 4, 5]))
    assert (low, high) == (pytest.approx(3 - 1.9632, abs=1e-3), pytest.approx(3 + 1.9632, abs=1e-3))
    studies = np.random.default_rng(0).normal(0.3, 1, (4000, 8))
    low, high = mean_interval(studies)
    assert np.mean((low < 0.3) & (0.3 < high)) == pytest.approx(0.95, abs=0.015)
    with pytest.raises(ValueError):
        mean_interval(np.array([1.0]))


def test_folds_separate_participants_and_use_every_trial_once(make_trials):
    trials = make_trials(participants=4)
    folds = list(leave_one_participant_out(trials))
    assert [fold.held_out_participant for fold in folds] == [1, 2, 3, 4]
    for fold in folds:
        assert {t.participant_id for t in fold.test} == {fold.held_out_participant}
        assert fold.held_out_participant not in {t.participant_id for t in fold.train}
        assert len(fold.train) + len(fold.test) == len(trials)
    tested = [id(trial) for fold in folds for trial in fold.test]
    assert sorted(tested) == sorted(id(trial) for trial in trials)


def test_one_participant_cannot_be_split(make_trials):
    with pytest.raises(ValueError):
        list(leave_one_participant_out(make_trials(participants=1)))
