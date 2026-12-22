"""Command line entry point: ``python3.13 -m src.main <command>``."""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, ConfigError, load_config
from src.data.download import download_dataset
from src.data.loader import Clock, build_dataset_report, load_dataset
from src.data.preprocessing import preprocess, read_variant
from src.evaluation.experiments import run_experiment, save_results
from src.models import ESTIMATORS

logger = logging.getLogger(__name__)


def show_info(config: Config) -> None:
    """Print the available models and the parameters that still need a value."""
    print("Models:")
    for name, cls in ESTIMATORS.items():
        print(f"  {name:<18}{'needs target' if cls.requires_target else 'target-free'}")
    unresolved = config.unresolved()
    print(f"\nUnresolved parameters ({len(unresolved)}):")
    for key in unresolved:
        print(f"  {key}")


def download(config: Config) -> None:
    """Fetch and verify the dataset."""
    folder = PROJECT_ROOT / config.get("paths.raw_data")
    fetched = download_dataset(PROJECT_ROOT / config.get("paths.manifest"), folder)
    logger.info("Dataset complete in %s (%d files fetched)", folder, fetched)


def validate(config: Config) -> None:
    """Check every raw file and write a quality report, one row per trial."""
    raw_dir = PROJECT_ROOT / config.get("paths.raw_data")
    trials = load_dataset(raw_dir, config, Clock.TIMESTAMPS, include_excluded=True)
    report = build_dataset_report(raw_dir, config, trials)
    path = PROJECT_ROOT / config.get("paths.results") / "dataset_report.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(path, index=False, float_format="%.4f")

    columns = ["lost_share", "trailing_loss_s", "skipped_time_s", "median_distance_px"]
    print("Median per participant:")
    print(report.groupby("participant")[["excluded", *columns]].median().round(3).to_string())
    used = report[~report["excluded"]]
    workload = used["n_back"].eq(0).map({True: "low", False: "high"}).rename("workload")
    print("\nMean per workload, without the excluded participants:")
    print(used.groupby(workload)[columns].mean().round(3).to_string())
    logger.info("Report on %d trials written to %s", len(report), path)


def evaluate(config: Config, names: Sequence[str]) -> None:
    """Run the offline experiments for the given models on both dataset variants."""
    raw_dir = PROJECT_ROOT / config.get("paths.raw_data")
    for variant_name in config.get("variants"):
        variant = read_variant(variant_name, config)
        trials = preprocess(load_dataset(raw_dir, config, variant.clock), variant)
        results = [result for name in names for result in run_experiment(name, trials, config)]
        path = save_results(results, PROJECT_ROOT / config.get("paths.results") / variant_name)
        logger.info("Results written to %s", path)


def run_realtime(config: Config) -> None:
    """Run the webcam application."""
    raise NotImplementedError("Phase 2, M6")


def build_parser() -> argparse.ArgumentParser:
    """Define the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--verbose", action="store_true", help="show debug messages")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("info", help="list models and unresolved parameters")
    commands.add_parser("download", help="fetch and verify the dataset (about 850 MB)")
    commands.add_parser("validate", help="check the raw files and write a quality report")
    evaluation = commands.add_parser("evaluate", help="run offline experiments")
    evaluation.add_argument("--models", nargs="+", choices=ESTIMATORS, default=list(ESTIMATORS))
    commands.add_parser("realtime", help="run the webcam application")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run a command and return the exit code."""
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        config = load_config(args.config)
        if args.command == "info":
            show_info(config)
        elif args.command == "download":
            download(config)
        elif args.command == "validate":
            validate(config)
        elif args.command == "evaluate":
            evaluate(config, args.models)
        else:
            run_realtime(config)
    except ConfigError as error:
        logger.error("%s", error)
        return 1
    except OSError as error:
        logger.error("%s: %s", type(error).__name__, error)
        return 1
    except NotImplementedError as error:
        logger.error("Not implemented yet (%s)", error)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
