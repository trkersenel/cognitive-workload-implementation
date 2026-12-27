"""Turns saved results into Markdown tables that compare them with the paper."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from src.contracts import FloatArray, TargetSpeed
from src.evaluation.experiments import ExperimentResult, Protocol, compare_models
from src.evaluation.metrics import Metrics, mean_interval

LABELS = {
    "kosch": "Kosch",
    "kalman": "Kalman",
    "bspline": "B-spline",
    "bspline_adaptive": "B-spline adaptive",
    "bspline_trained": "B-spline, trained threshold",
    "bspline_adaptive_trained": "B-spline adaptive, trained thresholds",
}
SCORES = ("accuracy", "precision", "recall", "f1", "mcc")
LEVELS = {0: "No task", 1: "1-back", 2: "2-back", 3: "3-back"}
MIDDLE_POSITION = 4  # of the seven trials in a session
LEVEL_HEADER = (*LEVELS.values(), "1-back minus no task", "3-back minus 1-back")

# Accuracy, precision, recall, F1 and MCC as printed in the paper.
PUBLISHED_TABLE_1 = {
    "circular-slow": (0.74, 0.85, 0.75, 0.77, 0.44),
    "circular-fast": (0.84, 0.93, 0.86, 0.88, 0.61),
    "rectangular-slow": (0.71, 0.88, 0.75, 0.77, 0.31),
    "rectangular-fast": (0.90, 0.97, 0.90, 0.92, 0.76),
    "sinusoidal-slow": (0.76, 0.88, 0.82, 0.82, 0.41),
    "sinusoidal-fast": (0.97, 0.97, 1.00, 0.98, 0.88),
}
PUBLISHED_TABLE_2 = {
    "kosch": (0.82, 0.90, 0.90, 0.90, 0.26),
    "kalman": (0.68, 0.94, 0.67, 0.77, 0.30),
    "bspline": (0.68, 0.94, 0.68, 0.79, 0.29),
    "bspline_adaptive": (0.75, 0.94, 0.75, 0.83, 0.36),
}


def markdown_table(header: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    """Format a Markdown table. Numbers get two decimals."""

    def text(cell: object) -> str:
        return f"{cell:.2f}" if isinstance(cell, float) else str(cell)

    lines = ["| " + " | ".join(header) + " |", "|---" * len(header) + "|"]
    lines += ["| " + " | ".join(text(cell) for cell in row) + " |" for row in rows]
    return "\n".join(lines) + "\n"


def select(
    results: Sequence[ExperimentResult], protocol: Protocol
) -> dict[tuple[str, str | None], ExperimentResult]:
    """Index the results of one protocol by model and condition."""
    return {(r.estimator, r.condition): r for r in results if r.protocol is protocol}


def mcc_interval(result: ExperimentResult, seed: int = 0, draws: int = 5000) -> tuple[float, float]:
    """Return a 95% bootstrap interval of the mean MCC over participants."""
    values = np.array([metrics.mcc for metrics in result.per_participant.values()])
    sample = np.random.default_rng(seed).integers(0, len(values), (draws, len(values)))
    low, high = np.percentile(values[sample].mean(axis=1), [2.5, 97.5])
    return float(low), float(high)


def with_interval(values: FloatArray | pd.Series) -> str:
    """Format the mean over people with its 95% interval."""
    low, high = mean_interval(values)
    return f"{np.mean(values):.2f} [{low:.2f}, {high:.2f}]"


def level_cells(decisions: pd.DataFrame, answer: str) -> list[str]:
    """Fill the columns of ``LEVEL_HEADER``: how often a model answered "high" at each task level.

    Args:
        decisions: One row per trial with the columns participant and n_back.
        answer: Column with the decision, 1 for high workload.
    """
    shares = decisions.pivot_table(index="participant", columns="n_back", values=answer)
    return [
        *(f"{shares[level].mean():.0%}" for level in LEVELS),
        with_interval(shares[1] - shares[0]),
        with_interval(shares[3] - shares[1]),
    ]


def _scores(metrics: Metrics) -> list[float]:
    return [getattr(metrics, name) for name in SCORES]


def table_2(results: Sequence[ExperimentResult]) -> str:
    """All models on all trials, next to the paper's Table 2."""
    rows: list[Sequence[object]] = []
    for (name, _), result in select(results, Protocol.ALL_TRIALS).items():
        if name in PUBLISHED_TABLE_2:
            rows.append((f"**{LABELS[name]}**", "paper", *PUBLISHED_TABLE_2[name], ""))
        low, high = mcc_interval(result)
        interval = f"{low:.2f} to {high:.2f}"
        rows.append((LABELS[name], "mean of folds", *_scores(result.fold_mean), interval))
        rows.append((LABELS[name], "pooled", *_scores(result.pooled), ""))
    baseline = next(iter(select(results, Protocol.ALL_TRIALS).values())).baseline
    rows.append(("Always \"high\"", "pooled", *_scores(baseline), ""))
    header = ("Model", "Source", "Accuracy", "Precision", "Recall", "F1", "MCC", "95% interval")
    return markdown_table(header, rows)


def table_1(results: Sequence[ExperimentResult]) -> str:
    """The Kosch model per condition, next to the paper's Table 1."""
    found = select(results, Protocol.PER_CONDITION)
    rows: list[Sequence[object]] = []
    for condition, published in PUBLISHED_TABLE_1.items():
        rows.append((f"**{condition}**", "paper", *published))
        rows.append((condition, "here", *_scores(found["kosch", condition].fold_mean)))
    header = ("Condition", "Source", "Accuracy", "Precision", "Recall", "F1", "MCC")
    return markdown_table(header, rows)


def condition_table(results: Sequence[ExperimentResult]) -> str:
    """MCC of every model in every condition."""
    found = select(results, Protocol.PER_CONDITION)
    names = list(dict.fromkeys(name for name, _ in found))
    rows = [
        (condition, *(found[name, condition].fold_mean.mcc for name in names))
        for condition in PUBLISHED_TABLE_1
    ]
    return markdown_table(("Condition", *(LABELS[name] for name in names)), rows)


def _slow_predictions(
    results: Sequence[ExperimentResult], protocol: Protocol
) -> dict[str, pd.DataFrame]:
    """Collect the decisions on all slow trials for each model, one row per trial."""
    found: dict[str, list[pd.DataFrame]] = {}
    for result in results:
        # The fast conditions borrow the slow trials without a task, which would then count twice.
        borrowed = (result.condition or "").endswith(TargetSpeed.FAST.value)
        if result.protocol is protocol and not borrowed:
            rows = result.predictions
            found.setdefault(result.estimator, []).append(
                rows[rows["speed"] == TargetSpeed.SLOW.value]
            )
    return {name: pd.concat(parts) for name, parts in found.items()}


def level_table(results: Sequence[ExperimentResult]) -> str:
    """Share of slow trials called high at each task level."""
    rows = [
        (LABELS[name], trained_on, *level_cells(decisions, "predicted"))
        for protocol, trained_on in (
            (Protocol.PER_CONDITION, "one condition"),
            (Protocol.ALL_TRIALS, "all trials"),
        )
        for name, decisions in _slow_predictions(results, protocol).items()
    ]
    return markdown_table(("Model", "Trained on", *LEVEL_HEADER), rows)


def order_table(order: pd.DataFrame) -> str:
    """In how many sessions each kind of trial was recorded first, second and so on."""
    counts = pd.crosstab([order["n_back"], order["speed"]], order["position"])
    rows = [
        (f"{LEVELS[n_back]}, {speed}", *map(int, row))
        for (n_back, speed), row in zip(counts.index, counts.to_numpy())
    ]
    return markdown_table(("Trial", *(f"Position {p}" for p in counts.columns)), rows)


def position_table(results: Sequence[ExperimentResult], order: pd.DataFrame) -> str:
    """Share of slow trials with a task called high, early and late in a session."""
    rows = []
    for name, decisions in _slow_predictions(results, Protocol.PER_CONDITION).items():
        keys = ["participant", "trajectory", "speed", "n_back"]
        found = decisions.merge(order, on=keys, validate="one_to_one")
        found = found[found["n_back"] > 0]
        late = found["position"] > MIDDLE_POSITION
        shares = found.pivot_table(index="participant", columns=late, values="predicted").dropna()
        rows.append(
            (
                LABELS[name],
                f"{shares[False].mean():.0%}",
                f"{shares[True].mean():.0%}",
                with_interval(shares[True] - shares[False]),
            )
        )
    header = ("Model", "Positions 2 to 4", "Positions 5 to 7", "Late minus early")
    return markdown_table(header, rows)


def participant_table(results: Sequence[ExperimentResult]) -> str:
    """MCC of every model for every held-out participant, all trials."""
    found = {name: r for (name, _), r in select(results, Protocol.ALL_TRIALS).items()}
    scores = {name: result.per_participant for name, result in found.items()}
    participants = next(iter(scores.values()))
    rows = [(str(p), *(scores[name][p].mcc for name in scores)) for p in participants]
    return markdown_table(("Participant", *(LABELS[name] for name in scores)), rows)


def confusion_table(results: Sequence[ExperimentResult]) -> str:
    """Confusion counts of every model, all trials."""
    rows = [
        (LABELS[name], r.confusion.tn, r.confusion.fp, r.confusion.fn, r.confusion.tp)
        for (name, _), r in select(results, Protocol.ALL_TRIALS).items()
    ]
    header = ("Model", "Low, correct", "Low, called high", "High, called low", "High, correct")
    return markdown_table(header, rows)


def runtime_table(results: Sequence[ExperimentResult]) -> str:
    """Time of one classification, from preprocessed gaze to the decision."""
    rows = [
        (LABELS[name], result.mean_inference_ms, result.predictions["inference_ms"].max())
        for (name, _), result in select(results, Protocol.ALL_TRIALS).items()
    ]
    return markdown_table(("Model", "Mean ms per trial", "Slowest trial, ms"), rows)


def significance_table(results: Sequence[ExperimentResult]) -> str:
    """ANOVA and Tukey HSD on the fold accuracies of the paper's four models."""
    found = select(results, Protocol.ALL_TRIALS)
    comparison = compare_models([found[name, None] for name in PUBLISHED_TABLE_2])
    rows = [("All four (ANOVA)", f"{comparison.anova_p:.2g}")]
    rows += [
        (f"{LABELS[a]} vs {LABELS[b]}", f"{p:.2g}")
        for (a, b), p in comparison.pairwise_p.items()
    ]
    return markdown_table(("Comparison", "p"), rows)


def diagnostics_tables(table: pd.DataFrame) -> str:
    """The control experiments and sensitivity checks."""

    def pivot(rows: pd.DataFrame, index: list[str]) -> str:
        wide = rows.pivot_table(index=index, columns="estimator", values="mcc", sort=False)
        body = [
            (*(key if isinstance(key, tuple) else (key,)), *map(float, values))
            for key, values in zip(wide.index, wide.to_numpy())
        ]
        return markdown_table((*index, *(LABELS[c] for c in wide.columns)), body)

    artifacts = table[(table["question"] == "artifacts") & (table["condition"] == "all")]
    speed = table[table["question"] == "speed"]
    sensitivity = table[table["question"] == "sensitivity"]
    rows = [
        (row["change"], LABELS[row["estimator"]], *(row[name] for name in SCORES))
        for _, row in sensitivity[sensitivity["condition"] == "all"].iterrows()
    ]
    rule = table[table["question"] == "rule"].iloc[0]
    kosch = sensitivity[sensitivity["condition"].isin(PUBLISHED_TABLE_1)]
    distances = []
    for change, found in kosch.groupby("change", sort=False):
        published = np.array([PUBLISHED_TABLE_1[condition] for condition in found["condition"]])
        difference = np.abs(found[list(SCORES)].to_numpy(float) - published).mean()
        distances.append((change, f"{difference:.3f}"))
    return "\n".join(
        [
            "### Recording artifacts, MCC on all trials\n",
            "B-spline thresholds are fitted on the training folds.\n",
            pivot(artifacts, ["variant", "change"]),
            "### A rule that never looks at a gaze position\n",
            'Answer "high" if the eyes were lost for most of the last second of the recording.',
            "No training, all 357 trials pooled.\n",
            markdown_table(
                ("Accuracy", "Precision", "Recall", "F1", "MCC"), [[rule[s] for s in SCORES]]
            ),
            "### Speed instead of workload, MCC in the fast conditions\n",
            "Both classes had a secondary task and differ only in target speed.",
            "A model that measures workload should score about 0.\n",
            pivot(speed, ["variant", "change", "condition"]),
            "### Other values for the assumptions, all trials, `as_published`\n",
            markdown_table(
                ("Change", "Model", "Accuracy", "Precision", "Recall", "F1", "MCC"), rows
            ),
            "### Which details of the Kosch model fit the paper best\n",
            "Mean absolute difference between the 30 scores of Table 1 and ours. This is an",
            "explanation of the remaining gap. No setting was changed because of it.\n",
            markdown_table(("Change", "Mean absolute difference"), distances),
        ]
    )


def build_report(
    results: dict[str, Sequence[ExperimentResult]],
    diagnostics: pd.DataFrame | None,
    order: pd.DataFrame | None = None,
) -> str:
    """Write all tables. Scores are means over participants unless a table says otherwise.

    Args:
        results: Output of ``load_results`` for each dataset variant.
        diagnostics: Output of ``run_diagnostics``.
        order: Output of ``read_recording_order``.
    """
    parts = [
        "# Result tables\n",
        "Generated by `python3.13 -m src.main report`. Do not edit. "
        "The interpretation is in [results.md](../results.md).\n",
    ]
    for variant, found in results.items():
        parts += [
            f"## Variant `{variant}`\n",
            f"Configuration {found[0].config_sha256[:12]}\n",
            "### All models, all trials (Table 2 of the paper)\n",
            table_2(found),
            "### Kosch model per condition (Table 1 of the paper)\n",
            table_1(found),
            "### MCC per trajectory and speed\n",
            condition_table(found),
            "### Slow trials called high, by difficulty of the task\n",
            "People spoke in every trial with a task and were silent without one, so only the last column",
            "cannot come from speaking. Differences have 95% intervals over the participants.\n",
            level_table(found),
            "### MCC per held-out participant, all trials\n",
            participant_table(found),
            "### Confusion matrices, all trials\n",
            confusion_table(found),
            "### Runtime\n",
            runtime_table(found),
            "### Significance of the accuracy differences\n",
            significance_table(found),
        ]
    if diagnostics is not None:
        parts += ["## Control experiments\n", diagnostics_tables(diagnostics)]
    if order is not None:
        parts += [
            "## Order of the recordings\n",
            "Number of sessions, from the timestamps in the files. A session is one participant with one",
            "trajectory and has seven trials.\n",
            order_table(order),
        ]
        for variant, found in results.items():
            parts += [
                f"### Slow trials with a task called high, early and late in a session, `{variant}`\n",
                "One model per condition. Trials without a task cannot be compared like this, because they",
                "always came first.\n",
                position_table(found, order),
            ]
    return "\n".join(parts)
