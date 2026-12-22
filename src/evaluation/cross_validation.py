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
    raise NotImplementedError("Phase 2, M2")
