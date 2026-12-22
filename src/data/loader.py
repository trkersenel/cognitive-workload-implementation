"""Reads the dataset of Kosch et al. (2018) into ``Trial`` objects.

This is the only module that knows the raw file format.
"""

from __future__ import annotations

from pathlib import Path

from src.config import Config
from src.contracts import Trial


def load_dataset(raw_dir: Path, config: Config) -> list[Trial]:
    """Load every usable trial.

    Args:
        raw_dir: Folder with the original, unmodified dataset files.
        config: Uses ``dataset.*``, including the excluded participants.

    Returns:
        Trials in screen pixels, sorted by participant. The paper's exclusions leave 357.

    Raises:
        FileNotFoundError: If ``raw_dir`` has no dataset files.
    """
    raise NotImplementedError("Phase 2, M1: the raw file format is not known yet")
