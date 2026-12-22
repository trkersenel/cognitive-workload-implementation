"""Figures of the offline experiments. Colors are safe for color blindness."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from src.evaluation.experiments import ExperimentResult, Protocol
from src.evaluation.report import (
    LABELS,
    PUBLISHED_TABLE_1,
    PUBLISHED_TABLE_2,
    mcc_interval,
    select,
)

INK, SECONDARY, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
VARIANT_COLORS = {"as_published": "#257de0", "controlled": "#f47230"}
VARIANT_LABELS = {"as_published": "Here, as published", "controlled": "Here, artifacts controlled"}
SEQUENTIAL = LinearSegmentedColormap.from_list("blue", ["#ffffff", "#84b9f3", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("polarity", ["#dc3c3d", "#efefef", "#257de0"])
STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "text.color": INK,
    "axes.labelcolor": SECONDARY,
    "axes.edgecolor": AXIS,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "xtick.color": SECONDARY,
    "ytick.color": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
}

Results = Mapping[str, Sequence[ExperimentResult]]


def _all_trials(results: Sequence[ExperimentResult]) -> dict[str, ExperimentResult]:
    return {name: r for (name, _), r in select(results, Protocol.ALL_TRIALS).items()}


def _short(name: str) -> str:
    return LABELS[name].replace(", trained", ",\ntrained")


def _heatmap(axes: Axes, values: np.ndarray, rows: Sequence[str], columns: Sequence[str]) -> None:
    axes.imshow(values, cmap=DIVERGING, vmin=-1, vmax=1, aspect="auto")
    axes.set_xticks(range(len(columns)), columns, rotation=30, ha="right", color=INK)
    axes.set_yticks(range(len(rows)), rows)
    axes.set_xticks(np.arange(len(columns) + 1) - 0.5, minor=True)
    axes.set_yticks(np.arange(len(rows) + 1) - 0.5, minor=True)
    axes.grid(which="minor", color="white", linewidth=2)
    axes.tick_params(which="both", length=0)
    axes.spines[:].set_visible(False)
    for (i, j), value in np.ndenumerate(values):
        color = "white" if abs(value) > 0.75 else INK
        axes.text(j, i, f"{value:.2f}", ha="center", va="center", color=color, fontsize=9)


def plot_model_comparison(results: Results) -> Figure:
    """MCC of every model on all trials, with the published value."""
    names = list(_all_trials(next(iter(results.values()))))
    figure, axes = plt.subplots(figsize=(8, 4.6), layout="constrained")
    offsets = np.linspace(-0.16, 0.16, len(results))
    for (variant, found), offset in zip(results.items(), offsets):
        for row, name in enumerate(names):
            result = _all_trials(found)[name]
            low, high = mcc_interval(result)
            axes.plot([low, high], [row + offset] * 2, color=VARIANT_COLORS[variant], linewidth=2)
            axes.plot(
                result.fold_mean.mcc,
                row + offset,
                "o",
                color=VARIANT_COLORS[variant],
                markersize=9,
                markeredgecolor="white",
                label=VARIANT_LABELS[variant] if row == 0 else None,
            )
    rows = [i for i, name in enumerate(names) if name in PUBLISHED_TABLE_2]
    published = [PUBLISHED_TABLE_2[names[i]][4] for i in rows]
    axes.plot(published, rows, "D", color=INK, ms=7, markerfacecolor="white", label="Paper")
    axes.axvline(0, color=SECONDARY, linewidth=1)
    axes.text(0.005, -0.62, 'always "high" = 0', color=SECONDARY, fontsize=9)
    axes.set_yticks(range(len(names)), [LABELS[name] for name in names])
    axes.set_ylim(len(names) - 0.5, -0.8)
    axes.set_xlabel("MCC, mean over 17 held-out participants with 95% interval")
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    figure.legend(loc="outside upper left", ncols=3, frameon=False)
    return figure


def plot_confusion_matrices(results: Results) -> Figure:
    """Confusion matrices on all trials, as shares of the true class."""
    names = list(_all_trials(next(iter(results.values()))))
    figure, grid = plt.subplots(
        len(results), len(names), figsize=(13, 5.4), layout="constrained", squeeze=False
    )
    for row, (variant, found) in zip(grid, results.items()):
        for axes, name in zip(row, names):
            c = _all_trials(found)[name].confusion
            counts = np.array([[c.tn, c.fp], [c.fn, c.tp]])
            shares = counts / counts.sum(axis=1, keepdims=True)
            axes.imshow(shares, cmap=SEQUENTIAL, vmin=0, vmax=1)
            for (i, j), share in np.ndenumerate(shares):
                color = "white" if share > 0.6 else INK
                label = f"{share:.0%}\n{counts[i, j]}"
                axes.text(j, i, label, ha="center", va="center", color=color)
            axes.set_xticks([0, 1], ["low", "high"])
            axes.set_yticks([0, 1], ["low", "high"])
            axes.tick_params(length=0)
            axes.spines[:].set_visible(False)
            axes.set_title(_short(name), fontsize=10)
        row[0].set_ylabel(f"{VARIANT_LABELS[variant]}\n\ntrue workload")
    figure.supxlabel("predicted workload", color=SECONDARY, fontsize=10)
    return figure


def plot_participants(results: Results) -> Figure:
    """MCC of every model for every held-out participant."""
    figure, grid = plt.subplots(
        1, len(results), figsize=(13, 6.4), layout="constrained", sharey=True, squeeze=False
    )
    for axes, (variant, found) in zip(grid[0], results.items()):
        models = _all_trials(found)
        scores = [[m.mcc for m in r.per_participant.values()] for r in models.values()]
        participants = next(iter(models.values())).per_participant
        rows = [f"P{participant}" for participant in participants]
        _heatmap(axes, np.array(scores).T, rows, [_short(name) for name in models])
        axes.set_title(f"{VARIANT_LABELS[variant]}: MCC per held-out participant")
    return figure


def plot_conditions(results: Results) -> Figure:
    """MCC of every model for every trajectory and speed."""
    figure, grid = plt.subplots(
        1, len(results), figsize=(13, 4.2), layout="constrained", sharey=True, squeeze=False
    )
    for axes, (variant, found) in zip(grid[0], results.items()):
        by_key = select(found, Protocol.PER_CONDITION)
        names = list(dict.fromkeys(name for name, _ in by_key))
        scores = [[by_key[n, c].fold_mean.mcc for n in names] for c in PUBLISHED_TABLE_1]
        _heatmap(axes, np.array(scores), list(PUBLISHED_TABLE_1), [_short(n) for n in names])
        axes.set_title(f"{VARIANT_LABELS[variant]}: MCC per condition")
    return figure


def plot_runtime(results: Results) -> Figure:
    """Average time to classify one trial of 24 seconds."""
    models = _all_trials(results["as_published"])
    names = [name for name in models if name in PUBLISHED_TABLE_2]
    times = [models[name].mean_inference_ms for name in names]
    figure, axes = plt.subplots(figsize=(7, 2.6), layout="constrained")
    axes.barh(names, times, height=0.5, color=VARIANT_COLORS["as_published"])
    for i, value in enumerate(times):
        axes.text(value + 0.05, i, f"{value:.1f}", va="center")
    axes.set_yticks(range(len(names)), [LABELS[name] for name in names])
    axes.invert_yaxis()
    axes.set_xlim(0, 1.1 * max(times))
    axes.set_xlabel("Milliseconds to classify one trial (24 s of gaze)")
    axes.grid(axis="x", color=GRID, linewidth=0.8)
    axes.set_axisbelow(True)
    axes.tick_params(length=0)
    return figure


FIGURES = {
    "model_comparison": plot_model_comparison,
    "confusion_matrices": plot_confusion_matrices,
    "participants": plot_participants,
    "conditions": plot_conditions,
    "runtime": plot_runtime,
}


def save_figures(results: Results, output_dir: Path) -> list[Path]:
    """Draw every figure and return the files."""
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    with plt.rc_context(STYLE):
        for name, plot in FIGURES.items():
            figure = plot(results)
            paths.append(output_dir / f"{name}.png")
            figure.savefig(paths[-1], dpi=150, facecolor="white")
            plt.close(figure)
    return paths
