"""Prepares the workload models for webcam conditions and decides whether they may be used.

The dataset was recorded at 250 Hz with an infrared tracker. A webcam delivers 30 samples per second
with much more noise, and the application judges short windows instead of whole trials. This module

1. makes the dataset look like webcam input: 30 Hz, simulated noise, smoothing, sliding windows,
2. measures every model under these conditions on held-out participants, and
3. stores the training features of each model that works.

The application loads the features for the noise level measured during calibration and trains the model
on them, which takes milliseconds and uses the same code as the offline experiments.

Only slow trials are used. The dataset has no fast trials with a low workload, so a model trained on
both speeds would learn to recognize speed. The noise is simulated as independent Gaussian noise. The
scores are therefore an estimate for webcam use, not a measurement of it.
"""

from __future__ import annotations

import json
import logging
import warnings
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from src.config import Config
from src.contracts import FloatArray, GazeSegment, TargetSpeed, Trial, WorkloadLevel
from src.data.loader import load_dataset
from src.data.preprocessing import (
    preprocess,
    read_variant,
    resample,
    sliding_windows,
    smooth_gaze,
)
from src.evaluation.metrics import count_confusion, metrics_from_confusion
from src.models import ESTIMATORS, create_estimator
from src.models.classifier import WorkloadEstimator

logger = logging.getLogger(__name__)

VARIANT = "controlled"  # without the recording artifacts that reveal the label
BOOTSTRAP_SAMPLES = 2000
# Gaze that is noisier than the training data looks like a high workload: with noise of 6.25% of the
# screen width, a Kalman model trained at 5% calls 96% of the low workload windows high.
MAX_NOISE_EXCESS = 1.1


class LiveModelError(ValueError):
    """The live models are missing or belong to another configuration."""


@dataclass(frozen=True)
class Validation:
    """Scores of one model under simulated webcam conditions.

    Attributes:
        model: Name of the model.
        noise: Simulated gaze noise, standard deviation as a fraction of the screen width.
        mcc: Mean over held-out participants. Each window is one decision.
        mcc_low, mcc_high: 95% bootstrap interval over participants.
        recall: Share of high workload windows recognized.
        specificity: Share of low workload windows recognized.
    """

    model: str
    noise: float
    mcc: float
    mcc_low: float
    mcc_high: float
    recall: float
    specificity: float

    @property
    def supported(self) -> bool:
        """True if the model is reliably better than chance."""
        return self.mcc_low > 0


@dataclass(frozen=True, eq=False)
class LiveModel:
    """A trained model together with the evidence for it.

    Attributes:
        estimator: Trained model, or None if it is not supported.
        validation: Scores at the noise level it was trained for.
        reason: Why the model cannot be used, or an empty string.
        feature_low, feature_high: Range of the training features. Outside it the model would
            extrapolate.
    """

    name: str
    estimator: WorkloadEstimator | None
    validation: Validation | None
    reason: str = ""
    feature_low: FloatArray | None = None
    feature_high: FloatArray | None = None

    def covers(self, features: FloatArray) -> bool:
        """Return True if features lie within the range seen in training."""
        rows = np.atleast_2d(features)
        return bool(np.all((rows >= self.feature_low) & (rows <= self.feature_high)))


def live_config(config: Config) -> Config:
    """Return the configuration with the settings that differ for live use."""
    for key, value in config.get("realtime.model_settings").items():
        config = config.with_value(key, value)
    return config


def fingerprint(config: Config) -> str:
    """Return a hash of all settings that influence the live models."""
    relevant = {
        key: config.get(key)
        for key in ("dataset", "preprocessing", f"variants.{VARIANT}", "kosch", "kalman", "bspline")
    }
    names = ("rate_hz", "smoothing_frames", "window_s", "step_s", "model_settings")
    relevant["realtime"] = {name: config.get(f"realtime.{name}") for name in names}
    return Config.hash_values(relevant)


def extract_window_features(
    estimator: WorkloadEstimator,
    gaze: GazeSegment,
    target_xy: FloatArray | None,
    scale_xy: FloatArray | None,
    smoothing_frames: int,
) -> FloatArray:
    """Smooth one window and compute its features. Training and live use both call this."""
    return estimator.extract_features(smooth_gaze(gaze, smoothing_frames), target_xy, scale_xy)


def add_noise(trial: Trial, noise: float, screen_width: float, rng: np.random.Generator) -> Trial:
    """Add independent Gaussian noise to the gaze, given as a fraction of the screen width."""
    if noise == 0:
        return trial
    xy = trial.gaze.xy + rng.normal(0, noise * screen_width, trial.gaze.xy.shape)
    return replace(trial, gaze=GazeSegment(trial.gaze.timestamps_s, xy, trial.gaze.space))


def load_slow_trials(raw_dir: Path, config: Config) -> list[Trial]:
    """Load the trials that the live models learn from, still at 250 Hz."""
    variant = read_variant(VARIANT, config)
    trials = preprocess(load_dataset(raw_dir, config, variant.clock), variant)
    return [trial for trial in trials if trial.speed is TargetSpeed.SLOW]


def path_range(trial: Trial) -> FloatArray:
    """Return the smallest and largest target coordinates, which set the scale of all windows."""
    return np.array([trial.target_xy.min(axis=0), trial.target_xy.max(axis=0)])


def window_features(
    estimator: WorkloadEstimator, webcam_trial: Trial, scale_xy: FloatArray, config: Config
) -> list[FloatArray]:
    """Compute the features of all windows of a trial.

    Args:
        estimator: Model whose features are needed. It does not have to be trained.
        webcam_trial: Trial that looks like webcam input: 30 Hz, with gaze noise.
        scale_xy: ``path_range`` of the whole trial.
        config: Configuration returned by ``live_config``.
    """
    windows = sliding_windows(
        webcam_trial, config.get("realtime.window_s"), config.get("realtime.step_s")
    )
    frames = config.get("realtime.smoothing_frames")
    return [
        extract_window_features(estimator, window.gaze, window.target_xy, scale_xy, frames)
        for window in windows
    ]


def build_features(
    name: str, noise: float, trials: Sequence[Trial], config: Config
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Compute the features of all windows.

    Args:
        name: Model name.
        noise: Simulated noise.
        trials: Preprocessed trials at 250 Hz.
        config: Configuration returned by ``live_config``.

    Returns:
        Features with one entry per window, workload labels and participants.
    """
    rng = np.random.default_rng(config.get("random_seed"))
    estimator = create_estimator(name, config)
    rate_hz, width = config.get("realtime.rate_hz"), config.get("dataset.screen_size_px")[0]
    features, labels, participants = [], [], []
    for trial in trials:
        noisy = add_noise(resample(trial, rate_hz), noise, width, rng)
        windows = window_features(estimator, noisy, path_range(trial), config)
        features += windows
        labels += [int(trial.workload)] * len(windows)
        participants += [trial.participant_id] * len(windows)
    return np.stack(features), np.array(labels), np.array(participants)


def validate(
    name: str,
    noise: float,
    features: FloatArray,
    labels: FloatArray,
    participants: FloatArray,
    config: Config,
) -> Validation:
    """Score a model with one participant held out at a time."""
    scores, recalls, specificities = [], [], []
    for participant in np.unique(participants):
        held_out = participants == participant
        estimator = create_estimator(name, config)
        estimator.fit_features(
            list(features[~held_out]), [WorkloadLevel(int(v)) for v in labels[~held_out]]
        )
        predicted = [int(estimator.predict_features(f).level) for f in features[held_out]]
        confusion = count_confusion(labels[held_out].tolist(), predicted)
        scores.append(metrics_from_confusion(confusion).mcc)
        recalls.append(confusion.tp / max(1, confusion.tp + confusion.fn))
        specificities.append(confusion.tn / max(1, confusion.tn + confusion.fp))
    rng = np.random.default_rng(config.get("random_seed"))
    means = rng.choice(scores, (BOOTSTRAP_SAMPLES, len(scores))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return Validation(
        name,
        noise,
        *(float(v) for v in (np.mean(scores), low, high, np.mean(recalls), np.mean(specificities))),
    )


_worker_trials: list[Trial] = []
_worker_config: Config


def _start_worker(raw_dir: Path, config: Config) -> None:
    global _worker_trials, _worker_config
    threadpool_limits(1)  # the processes already use all fast cores
    _worker_trials = load_slow_trials(raw_dir, config)
    _worker_config = config


def _run_job(job: tuple[str, float, Path]) -> Validation:
    name, noise, folder = job
    features, labels, participants = build_features(name, noise, _worker_trials, _worker_config)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = validate(name, noise, features, labels, participants, _worker_config)
    if result.supported:
        np.savez_compressed(
            _feature_file(folder, name, noise), features=features, labels=labels
        )
    return result


def _feature_file(folder: Path, name: str, noise: float) -> Path:
    return folder / f"{name}_noise_{noise:.3f}.npz"


def train_live_models(raw_dir: Path, folder: Path, config: Config) -> list[Validation]:
    """Validate every model at every noise level and store the features of the supported ones."""
    prepared = live_config(config)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*_noise_*.npz"):
        old.unlink()
    jobs = [
        (name, float(noise), folder)
        for noise in config.get("realtime.noise_levels")
        for name in ESTIMATORS
    ]
    with ProcessPoolExecutor(4, initializer=_start_worker, initargs=(raw_dir, prepared)) as pool:
        results = list(pool.map(_run_job, jobs))
    content = {"fingerprint": fingerprint(config), "validation": [asdict(r) for r in results]}
    (folder / "validation.json").write_text(json.dumps(content, indent=2), encoding="utf-8")
    return results


def load_validation(folder: Path, config: Config) -> list[Validation]:
    """Read the stored scores, and refuse them if the settings have changed since."""
    path = folder / "validation.json"
    if not path.is_file():
        raise LiveModelError("No live models yet. Run: python3.13 -m src.main train-live")
    content = json.loads(path.read_text(encoding="utf-8"))
    if content["fingerprint"] != fingerprint(config):
        raise LiveModelError(
            "The model settings changed. Run again: python3.13 -m src.main train-live"
        )
    return [Validation(**row) for row in content["validation"]]


def choose_noise_level(sample_noise: float, levels: Sequence[float]) -> float | None:
    """Return the closest trained noise level, or None if the gaze is noisier than all of them."""
    if not np.isfinite(sample_noise) or sample_noise > MAX_NOISE_EXCESS * max(levels):
        return None
    return float(min(levels, key=lambda level: abs(level - sample_noise)))


def find_objection(name: str, level: float, validation: Sequence[Validation]) -> str:
    """Return why a model must not be used at a noise level, or an empty string.

    A model must have passed at every noise level up to this one. Passing only at a higher level is more
    likely chance than ability, because less noise cannot make the task harder.
    """
    rows = {v.noise: v for v in validation if v.model == name}
    if level not in rows:
        return f"not validated at noise {level:.1%}"
    if not rows[level].supported:
        return f"not better than chance on held-out people (MCC {rows[level].mcc:.2f})"
    if any(noise < level and not row.supported for noise, row in rows.items()):
        return "not better than chance with less gaze noise, so this result may be luck"
    return ""


def load_live_models(
    folder: Path, config: Config, sample_noise: float, objection: str = ""
) -> list[LiveModel]:
    """Train every supported model for the noise measured during calibration.

    Args:
        folder: Output of ``train_live_models``.
        config: Project configuration.
        sample_noise: Noise as a fraction of the screen width.
        objection: Why no model may be used, for example a poor calibration. Empty if there is nothing.

    Models that cannot be used are returned too, with the reason and without an estimator.
    """
    validation = load_validation(folder, config)
    level = choose_noise_level(sample_noise, config.get("realtime.noise_levels"))
    prepared = live_config(config)
    models = []
    for name in ESTIMATORS:
        if objection:
            models.append(LiveModel(name, None, None, objection))
            continue
        if level is None:
            reason = f"gaze noise {sample_noise:.1%} of the screen width is above the tested range"
            models.append(LiveModel(name, None, None, reason))
            continue
        scores = next((v for v in validation if v.model == name and v.noise == level), None)
        reason = find_objection(name, level, validation)
        if reason:
            models.append(LiveModel(name, None, scores, reason))
        else:
            models.append(_train(folder, name, level, scores, prepared))
    return models


def _train(
    folder: Path, name: str, level: float, scores: Validation, config: Config
) -> LiveModel:
    with np.load(_feature_file(folder, name, level), allow_pickle=False) as stored:
        features, labels = stored["features"], stored["labels"]
    estimator = create_estimator(name, config)
    estimator.fit_features(list(features), [WorkloadLevel(int(v)) for v in labels])
    # One row per window (Kosch, Kalman) or per segment (B-splines).
    rows = features.reshape(-1, features.shape[-1])
    return LiveModel(name, estimator, scores, "", rows.min(axis=0), rows.max(axis=0))
