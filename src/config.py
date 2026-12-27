"""Access to the central configuration file."""

from __future__ import annotations

import copy
import hashlib
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"

SECTIONS = (
    "paths",
    "dataset",
    "preprocessing",
    "variants",
    "kosch",
    "kalman",
    "bspline",
    "evaluation",
    "stimulus",
    "webcam",
    "calibration",
    "realtime",
)  # "study" is missing here, because sessions recorded before it existed must stay readable


class ConfigError(ValueError):
    """The configuration file is missing, malformed or lacks a key."""


class UnresolvedParameterError(ConfigError):
    """A parameter is null because its value has not been found in the paper."""


class Config:
    """Read-only view of the configuration with dotted keys, e.g. ``kalman.svm_c``."""

    def __init__(self, values: dict[str, Any]) -> None:
        missing = [name for name in SECTIONS if not isinstance(values.get(name), dict)]
        if missing:
            raise ConfigError(f"Missing configuration sections: {', '.join(missing)}")
        self._values = values

    def get(self, key: str) -> Any:
        """Return the value at ``key``, or raise if it is absent or still null."""
        value = self._lookup(key)
        if value is None:
            raise UnresolvedParameterError(
                f"'{key}' is not resolved yet. See section 6 of docs/paper_analysis.md."
            )
        return value

    def _lookup(self, key: str) -> Any:
        value: Any = self._values
        for part in key.split("."):
            if not isinstance(value, dict) or part not in value:
                raise ConfigError(f"Unknown configuration key: {key}")
            value = value[part]
        return value

    def with_value(self, key: str, value: Any) -> Config:
        """Return a copy with one existing key changed, for sensitivity checks."""
        self._lookup(key)
        values = copy.deepcopy(self._values)
        *parents, last = key.split(".")
        section = values
        for part in parents:
            section = section[part]
        section[last] = value
        return Config(values)

    def to_dict(self) -> dict[str, Any]:
        """Return a copy of all values, to be stored with recordings."""
        return copy.deepcopy(self._values)

    def sha256(self) -> str:
        """Return a hash of all values, stored with results to make them traceable."""
        return self.hash_values(self._values)

    @staticmethod
    def hash_values(values: dict[str, Any]) -> str:
        """Return a hash that does not depend on the order of the keys."""
        return hashlib.sha256(json.dumps(values, sort_keys=True).encode()).hexdigest()

    def unresolved(self) -> list[str]:
        """Return the dotted keys of all null parameters."""
        return list(_null_keys(self._values))


def _null_keys(values: dict[str, Any], prefix: str = "") -> Iterator[str]:
    for name, value in values.items():
        key = f"{prefix}{name}"
        if value is None:
            yield key
        elif isinstance(value, dict):
            yield from _null_keys(value, f"{key}.")


def load_config(path: Path = DEFAULT_CONFIG_PATH) -> Config:
    """Read a YAML configuration file."""
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(f"Configuration file not found: {path}") from error
    except yaml.YAMLError as error:
        raise ConfigError(f"Invalid YAML in {path}: {error}") from error
    if not isinstance(values, dict):
        raise ConfigError(f"{path} must contain a mapping at the top level")
    return Config(values)
