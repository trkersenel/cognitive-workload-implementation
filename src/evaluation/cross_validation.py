"""Splits that never put one participant in both training and test data."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from src.contracts import Trial


@dataclass(frozen=True)
class Fold:
    """One cross-validation split."""

    held_out_participant: int
    train: list[Trial]
    test: list[Trial]


def leave_one_participant_out(trials: Sequence[Trial]) -> Iterator[Fold]:
    """Yield one fold per participant (the paper's leave-one-group-out scheme)."""
    participants = sorted({trial.participant_id for trial in trials})
    if len(participants) < 2:
        raise ValueError("Leave-one-participant-out needs at least two participants")
    for participant in participants:
        yield Fold(
            held_out_participant=participant,
            train=[trial for trial in trials if trial.participant_id != participant],
            test=[trial for trial in trials if trial.participant_id == participant],
        )
