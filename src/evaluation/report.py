"""Turns saved results into Markdown tables that compare them with the paper."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

from src.evaluation.experiments import ExperimentResult, Protocol, compare_models
from src.evaluation.metrics import Metrics

LABELS = {
    "kosch": "Kosch",
    "kalman": "Kalman",
    "bspline": "B-spline",
    "bspline_adaptive": "B-spline adaptive",
    "bspline_trained": "B-spline, trained threshold",
    "bspline_adaptive_trained": "B-spline adaptive, trained thresholds",
}
SCORES = ("accuracy", "precision", "recall", "f1", "mcc")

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
    results: dict[str, Sequence[ExperimentResult]], diagnostics: pd.DataFrame | None
) -> str:
    """Write all tables. Scores are means over participants unless a table says otherwise."""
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
    return "\n".join(parts)
