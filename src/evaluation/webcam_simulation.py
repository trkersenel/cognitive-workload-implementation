"""Simulates the webcam study of Phase 2C on the dataset, before anybody takes part.

A model learns from undisturbed trials and judges trials of people it has never seen. Their gaze is changed
in ways a webcam may change it: more noise, vertical movements that are measured too small, and a jump of
the gaze point with every spoken digit. Drawing people and trials from these decisions then shows how likely
a study of a given size is to succeed.

The simulation is optimistic, because real webcam gaze has more errors than these. It also has no trials in
which people only repeat digits. 1-back trials stand in for them: people speak in both.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from src.config import Config
from src.contracts import FloatArray, GazeSegment, Trial, WorkloadLevel
from src.data.preprocessing import resample, sliding_windows
from src.evaluation.cross_validation import leave_one_participant_out
from src.evaluation.live_models import (
    add_noise,
    live_config,
    load_slow_trials,
    path_range,
    window_features,
)
from src.evaluation.metrics import mean_interval
from src.evaluation.report import (
    LABELS,
    LEVEL_HEADER,
    level_cells,
    markdown_table,
    with_interval,
)
from src.models import create_estimator

NO_TASK, ONE_BACK, THREE_BACK = 0, 1, 3
POWER, SIGNIFICANCE = 0.84, 1.96  # normal quantiles for 80% power and a two-sided test at 5%


@dataclass(frozen=True)
class Disturbance:
    """What a webcam does to the gaze of the people a model is tested on.

    Attributes:
        vertical_share: Part of the vertical movement that the measured gaze follows. 1 is all of it.
        speech_shift: How far each spoken digit moves the gaze point down, as a fraction of the
            screen height.
        word_s: Time in which a spoken digit moves the gaze point down and back again.
    """

    vertical_share: float = 1.0
    speech_shift: float = 0.0
    word_s: float = 0.4


NONE = Disturbance()


@dataclass(frozen=True)
class Scenario:
    """One run of the simulation.

    Attributes:
        model: Name of the model.
        thresholds: Where the thresholds of the B-spline models come from: published or training.
        noise: Gaze noise as a fraction of the screen width.
        disturbances: Each of them is applied to all tested trials.
        levels: n-back levels of the tested trials. Training always uses all of them.
        draw: Number of the random draw. Another draw has other noise and other times of the digits.
    """

    model: str
    thresholds: str
    noise: float
    disturbances: tuple[Disturbance, ...] = (NONE,)
    levels: tuple[int, ...] = (0, 1, 2, 3)
    draw: int = 0


def shrink_vertical(trial: Trial, share: float) -> Trial:
    """Let the gaze follow only a share of the vertical movement, around the middle of the target."""
    middle = path_range(trial)[:, 1].mean()
    xy = trial.gaze.xy.copy()
    xy[:, 1] = middle + share * (xy[:, 1] - middle)
    return replace(trial, gaze=GazeSegment(trial.gaze.timestamps_s, xy, trial.gaze.space))


def add_speech(
    trial: Trial, shift_px: float, first_s: float, interval_s: float, word_s: float
) -> Trial:
    """Move the gaze point down and back again during each spoken digit.

    Args:
        trial: Trial to change.
        shift_px: Largest shift during a digit.
        first_s: Start of the first digit after the start of the trial.
        interval_s: Time between the starts of two digits.
        word_s: How long a digit moves the gaze point.
    """
    since_digit = np.mod(trial.gaze.timestamps_s - trial.gaze.timestamps_s[0] - first_s, interval_s)
    xy = trial.gaze.xy.copy()
    xy[:, 1] += shift_px * np.where(since_digit < word_s, np.sin(np.pi * since_digit / word_s), 0)
    return replace(trial, gaze=GazeSegment(trial.gaze.timestamps_s, xy, trial.gaze.space))


def judge_held_out(scenario: Scenario, trials: Sequence[Trial], config: Config) -> pd.DataFrame:
    """Let a model judge the trials of people it was not trained on.

    Args:
        scenario: What to simulate.
        trials: Output of ``load_slow_trials``.
        config: Configuration returned by ``live_config``.

    Returns:
        One row per tested trial and disturbance. ``called_high`` is True if the model answered "high" in
        more than half of the windows.
    """
    config = config.with_value("bspline.threshold_source", scenario.thresholds)
    extractor = create_estimator(scenario.model, config)
    width, height = config.get("dataset.screen_size_px")
    interval_s = config.get("study.digit_interval_s")

    def read(number: int, disturbance: Disturbance) -> list[FloatArray]:
        # The random numbers belong to the trial, so that results differ only because of the disturbance.
        rng = np.random.default_rng([config.get("random_seed"), scenario.draw, number])
        first_s = rng.uniform(0, interval_s)
        trial = shrink_vertical(trials[number], disturbance.vertical_share)
        shift_px = disturbance.speech_shift * height
        trial = add_speech(trial, shift_px, first_s, interval_s, disturbance.word_s)
        noisy = add_noise(resample(trial, config.get("realtime.rate_hz")), scenario.noise, width, rng)
        return window_features(extractor, noisy, path_range(trial), config)

    numbers = {id(trial): number for number, trial in enumerate(trials)}
    undisturbed = [read(number, NONE) for number in range(len(trials))]
    rows = []
    for fold in leave_one_participant_out(trials):
        model = create_estimator(scenario.model, config)
        model.fit_features(
            [window for trial in fold.train for window in undisturbed[numbers[id(trial)]]],
            [trial.workload for trial in fold.train for _ in undisturbed[numbers[id(trial)]]],
        )
        for trial in fold.test:
            if trial.n_back not in scenario.levels:
                continue
            number = numbers[id(trial)]
            for disturbance in scenario.disturbances:
                windows = undisturbed[number] if disturbance == NONE else read(number, disturbance)
                answers = [model.predict_features(window).level for window in windows]
                rows.append(
                    {
                        "model": scenario.model,
                        "thresholds": scenario.thresholds,
                        "noise": scenario.noise,
                        "draw": scenario.draw,
                        **asdict(disturbance),
                        "participant": trial.participant_id,
                        "trajectory": trial.trajectory.value,
                        "n_back": trial.n_back,
                        "called_high": answers.count(WorkloadLevel.HIGH) > len(answers) / 2,
                    }
                )
    return pd.DataFrame(rows)


def share_weak_vertical(trials: Sequence[Trial], config: Config) -> dict[WorkloadLevel, float]:
    """Return which share of windows a limit on the vertical gaze would remove, for each workload.

    A window is removed if the gaze follows less than ``weak_vertical_limit`` of the target's vertical
    movement.
    """
    rng = np.random.default_rng(config.get("random_seed"))
    width, _ = config.get("dataset.screen_size_px")
    noise = config.get("study.simulation.noise")
    limit = config.get("study.simulation.weak_vertical_limit")
    removed: dict[WorkloadLevel, list[bool]] = {level: [] for level in WorkloadLevel}
    for trial in trials:
        noisy = add_noise(resample(trial, config.get("realtime.rate_hz")), noise, width, rng)
        for window in sliding_windows(
            noisy, config.get("realtime.window_s"), config.get("realtime.step_s")
        ):
            slope = np.polyfit(window.target_xy[:, 1], window.gaze.xy[:, 1], 1)[0]
            removed[trial.workload].append(bool(slope < limit))
    return {level: float(np.mean(values)) for level, values in removed.items()}


def called_high(decisions: pd.DataFrame, levels: Sequence[int]) -> FloatArray:
    """Return each person's share of trials called high at some task levels, sorted by person."""
    rows = decisions[decisions["n_back"].isin(levels)]
    return rows.groupby("participant")["called_high"].mean().to_numpy(np.float64)


def balanced_accuracy(low: FloatArray, high: FloatArray) -> FloatArray:
    """Return each person's balanced accuracy from the shares called high in both conditions."""
    return (1 - low + high) / 2


def chance_of_success(
    low: FloatArray,
    high: FloatArray,
    people: int,
    trials: int,
    effect: float,
    studies: int,
    rng: np.random.Generator,
) -> float:
    """Return the share of simulated studies whose main test succeeds.

    A test succeeds if the 95% interval of the mean balanced accuracy over people lies above 0.5.

    Args:
        low, high: Share of trials called high in the two conditions, one value per person of the dataset.
        people: Test people of a study. They are drawn from the people of the dataset.
        trials: Trials of each person in each condition.
        effect: 1 keeps the difference between the conditions. With 0.5, half of the high workload trials
            are judged as if they had a low workload.
        studies: Number of simulated studies.
        rng: Source of the draws.
    """
    drawn = rng.integers(0, len(low), (studies, people))
    chance_low, chance_high = low[drawn], effect * high[drawn] + (1 - effect) * low[drawn]
    scores = balanced_accuracy(
        rng.binomial(trials, chance_low) / trials, rng.binomial(trials, chance_high) / trials
    )
    lower, _ = mean_interval(scores)
    return float(np.mean(lower > 0.5))


def people_needed(differences: FloatArray) -> float:
    """Return how many people are needed for an 80% chance to show that a mean difference is not zero."""
    mean = differences.mean()
    if mean == 0:
        return float("inf")
    return float(np.ceil(((SIGNIFICANCE + POWER) * differences.std(ddof=1) / mean) ** 2))


def planned_scenarios(config: Config) -> list[Scenario]:
    """List what the study plan is based on. The main model comes first."""
    settings = config.get("study.simulation")
    main_model, noise = config.get("realtime.estimator"), settings["noise"]
    vertical = tuple(Disturbance(vertical_share=share) for share in settings["vertical_shares"])
    speech = tuple(
        Disturbance(speech_shift=shift, word_s=word_s)
        for shift in settings["speech_shifts"]
        for word_s in settings["word_s"]
    )
    scenarios = []
    for draw in range(settings["draws"]):
        scenarios += [
            Scenario(main_model, "published", noise, (NONE, *vertical), draw=draw),
            Scenario(main_model, "published", noise, speech, (NO_TASK, THREE_BACK), draw),
            Scenario("bspline", "training", noise, draw=draw),
            Scenario("bspline_adaptive", "training", noise, draw=draw),
        ]
    # These give the same answer to every trial, so other random numbers change nothing.
    constant = ("bspline", "bspline_adaptive", "kosch")
    return scenarios + [Scenario(name, "published", noise) for name in constant]


_worker_trials: list[Trial] = []
_worker_config: Config


def _start_worker(trials: list[Trial], config: Config) -> None:
    global _worker_trials, _worker_config
    threadpool_limits(1)  # the processes already use all fast cores
    _worker_trials, _worker_config = trials, config


def _run_scenario(scenario: Scenario) -> pd.DataFrame:
    return judge_held_out(scenario, _worker_trials, _worker_config)


def run_simulation(
    raw_dir: Path, config: Config
) -> tuple[pd.DataFrame, dict[WorkloadLevel, float]]:
    """Run all planned scenarios in parallel. Takes about one minute.

    Returns:
        The decisions of ``judge_held_out``, and the output of ``share_weak_vertical``.
    """
    config = live_config(config)
    trials = load_slow_trials(raw_dir, config)
    with ProcessPoolExecutor(4, initializer=_start_worker, initargs=(trials, config)) as pool:
        decisions = pd.concat(pool.map(_run_scenario, planned_scenarios(config)))
    return decisions.reset_index(drop=True), share_weak_vertical(trials, config)


# Tables

Select = Callable[..., pd.DataFrame]


def build_study_report(
    decisions: pd.DataFrame, weak: dict[WorkloadLevel, float], config: Config
) -> str:
    """Write the tables behind the study plan."""
    settings = config.get("study.simulation")
    main_model = config.get("realtime.estimator")

    def under(rows: pd.DataFrame, **changes: float) -> pd.DataFrame:
        """Return the decisions made under one disturbance."""
        for column, value in {**asdict(NONE), **changes}.items():
            rows = rows[rows[column] == value]
        return rows

    select = partial(under, decisions[decisions["model"] == main_model])
    parts = [
        "# Simulation behind the study plan\n",
        "Generated by `python3.13 -m src.main simulate-study`. Do not edit. The "
        "[Phase 2C plan](../phase_2c_plan.md) describes the study.\n",
        "All numbers come from the slow trials of the dataset, reduced to 30 Hz with simulated gaze noise "
        f"of {settings['noise']:.0%} of the screen width. A trial is called high if the model answers "
        f"\"high\" in most of its {config.get('realtime.window_s'):.0f} s windows. Each of the "
        f"{decisions['participant'].nunique()} people was held out of the training once. Everything is an "
        f"average over {settings['draws']} random draws of the noise. Intervals are 95% intervals over "
        "people.\n",
        "## Models, no task against 1- to 3-back\n",
        _model_table(under(decisions), main_model),
        f"## Trials called high by the {LABELS[main_model]} model, by difficulty of the task\n",
        markdown_table(LEVEL_HEADER, [level_cells(select(), "called_high")]),
        "## Vertical movement measured too small\n",
        _vertical_table(select, settings["vertical_shares"]),
        f"Dropping windows whose gaze follows less than {settings['weak_vertical_limit']:.0%} of the "
        f"vertical movement would remove {weak[WorkloadLevel.HIGH]:.1%} of the high and "
        f"{weak[WorkloadLevel.LOW]:.1%} of the low workload windows.\n",
        "## Speaking moves the gaze point\n",
        f"Every {config.get('study.digit_interval_s')} s, a spoken digit moves the gaze down and back "
        "again. The size alone does not tell the harm: the model follows slow movements.\n",
        _speech_table(select, settings["speech_shifts"], settings["word_s"]),
        "## Chance that a main test succeeds\n",
        f"{config.get('study.trials_per_condition')} trials per condition and person. The dataset has no "
        "trials in which digits are only repeated, so 1-back stands in for them.\n",
        _power_table(select(), config),
    ]
    return "\n".join(parts)


def _score_levels(decisions: pd.DataFrame) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Return shares called high without and with a task, and the balanced accuracy, for each person."""
    low, high = called_high(decisions, [NO_TASK]), called_high(decisions, [1, 2, 3])
    return low, high, balanced_accuracy(low, high)


def _model_table(decisions: pd.DataFrame, main_model: str) -> str:
    _, _, best = _score_levels(decisions[decisions["model"] == main_model])
    rows = []
    for (model, thresholds), found in decisions.groupby(["model", "thresholds"], sort=False):
        low, high, scores = _score_levels(found)
        rows.append(
            (
                LABELS[model + ("_trained" if thresholds == "training" else "")],
                f"{high.mean():.0%}",
                f"{1 - low.mean():.0%}",
                with_interval(scores),
                "" if model == main_model else f"{people_needed(best - scores):.0f}",
            )
        )
    better = f"People for an 80% chance to show that {LABELS[main_model]} is better"
    header = ("Model", "High recognized", "Low recognized", "Balanced accuracy", better)
    return markdown_table(header, rows)


def _vertical_table(select: Select, vertical_shares: Sequence[float]) -> str:
    rows = [
        (f"{share:.0%}", with_interval(_score_levels(select(vertical_share=share))[2]))
        for share in (NONE.vertical_share, *vertical_shares)
    ]
    header = ("Vertical movement followed", "Balanced accuracy, no task against 1- to 3-back")
    return markdown_table(header, rows)


def _speech_table(
    select: Select, speech_shifts: Sequence[float], word_s: Sequence[float]
) -> str:
    silent = called_high(select(), [NO_TASK])
    rows = []
    for shift in (NONE.speech_shift, *speech_shifts):
        # Without a shift, the length of a digit makes no difference.
        found = [select(speech_shift=shift, word_s=s) if shift else select() for s in word_s]
        speaking, task = called_high(found[0], [NO_TASK]), called_high(found[0], [THREE_BACK])
        rows.append(
            (
                f"{shift:.0%}",
                *(f"{called_high(rows_, [NO_TASK]).mean():.0%}" for rows_ in found),
                f"{task.mean():.0%}",
                float(balanced_accuracy(silent, task).mean()),
                float(balanced_accuracy(speaking, task).mean()),
            )
        )
    header = (
        "Shift, share of the screen height",
        *(f"Low workload called high, {s} s per digit" for s in word_s),
        f"3-back called high, {word_s[0]} s",
        "Balanced accuracy, silent low against speaking 3-back",
        "Balanced accuracy, speaking low against speaking 3-back",
    )
    return markdown_table(header, rows)


def _power_table(decisions: pd.DataFrame, config: Config) -> str:
    settings = config.get("study.simulation")
    trials, studies = config.get("study.trials_per_condition"), settings["studies"]
    rng = np.random.default_rng(config.get("random_seed"))
    task = called_high(decisions, [THREE_BACK])
    controls = [called_high(decisions, [level]) for level in (NO_TASK, ONE_BACK)]
    rows = [
        (
            people,
            *(
                f"{chance_of_success(low, task, people, trials, effect, studies, rng):.0%}"
                for effect in (1.0, 0.5)
                for low in controls
            ),
        )
        for people in settings["people"]
    ]
    tests = ("No task against 3-back", "1-back against 3-back")
    header = ("Test people", *tests, *(f"{test}, half the effect" for test in tests))
    return markdown_table(header, rows)
