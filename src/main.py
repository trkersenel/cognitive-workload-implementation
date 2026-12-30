"""Command line entry point: ``python3.13 -m src.main <command>``."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from src.app import SessionCancelled, SessionRunner, TrialPlan
from src.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, ConfigError, load_config
from src.data.download import download_dataset, download_face_model
from src.data.loader import Clock, build_dataset_report, load_dataset, read_recording_order
from src.data.preprocessing import preprocess, read_variant
from src.evaluation.diagnostics import run_diagnostics
from src.evaluation.experiments import load_results, run_models, save_results
from src.evaluation.live_models import (
    LiveModelError,
    find_objection,
    load_validation,
    train_live_models,
)
from src.evaluation.report import build_report
from src.evaluation.webcam_simulation import build_study_report, run_simulation
from src.eye_tracking.calibration import CalibrationError
from src.eye_tracking.feeds import GazeFeed, SimulatedFeed, WebcamFeed
from src.eye_tracking.gaze_estimation import FaceLandmarkGazeEstimator, GazeModel, PoseFit
from src.eye_tracking.webcam import Webcam
from src.models import ESTIMATORS
from src.performance import ResourceMeter, format_summary, summarize_latency, summarize_rate
from src.performance import summarize_session
from src.recording import SessionError, SessionWriter, count_differences, read_session, replay
from src.stimulus import create_stimulus
from src.study.gaze_quality import evaluate_gaze_check, format_gaze_check, plan_gaze_check
from src.study.speech_check import (
    evaluate_speech_check,
    format_speech_check,
    plan_speech_check,
)
from src.visualization.dashboard import OpenCvDisplay, read_screen_info
from src.visualization.figures import save_figures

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
        path = save_results(
            run_models(names, trials, config),
            PROJECT_ROOT / config.get("paths.results") / variant_name,
        )
        logger.info("Results written to %s", path)


def diagnose(config: Config) -> None:
    """Find the recording order, then run the control experiments and sensitivity checks."""
    raw_dir = PROJECT_ROOT / config.get("paths.raw_data")
    folder = PROJECT_ROOT / config.get("paths.results")
    folder.mkdir(parents=True, exist_ok=True)
    read_recording_order(raw_dir, config).to_csv(folder / "recording_order.csv", index=False)
    table = run_diagnostics(raw_dir, config)
    table.to_csv(folder / "diagnostics.csv", index=False, float_format="%.4f")
    logger.info("%d rows written to %s", len(table), folder / "diagnostics.csv")


def simulate_study(config: Config) -> None:
    """Estimate on the dataset how the webcam study could turn out."""
    decisions, weak = run_simulation(PROJECT_ROOT / config.get("paths.raw_data"), config)
    path = PROJECT_ROOT / config.get("paths.results") / "study_simulation.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    decisions.to_csv(path, index=False)
    path = PROJECT_ROOT / config.get("paths.report") / "study_simulation.md"
    path.write_text(build_study_report(decisions, weak, config), encoding="utf-8")
    logger.info("Tables written to %s", path)


def report(config: Config) -> None:
    """Turn the saved results into the tables and figures in docs/results."""
    saved = PROJECT_ROOT / config.get("paths.results")
    results = {name: load_results(saved / name) for name in config.get("variants")}
    diagnostics, order = (
        pd.read_csv(path) if path.exists() else None
        for path in (saved / "diagnostics.csv", saved / "recording_order.csv")
    )
    output = PROJECT_ROOT / config.get("paths.report")
    save_figures(results, output)
    text = build_report(results, diagnostics, order)
    (output / "tables.md").write_text(text, encoding="utf-8")
    logger.info("Tables and figures written to %s", output)


def fetch_face_model(config: Config) -> None:
    """Fetch and verify MediaPipe's face model."""
    path = PROJECT_ROOT / config.get("webcam.face_model")
    url, sha256 = config.get("webcam.face_model_url"), config.get("webcam.face_model_sha256")
    fetched = download_face_model(url, sha256, path)
    logger.info("Face model %s in %s", "downloaded" if fetched else "already complete", path)


def train_live(config: Config) -> None:
    """Validate the models under webcam conditions and prepare the usable ones."""
    raw_dir = PROJECT_ROOT / config.get("paths.raw_data")
    folder = PROJECT_ROOT / config.get("realtime.live_models")
    print(f"{'model':<18}{'noise':>6}{'MCC':>7}  95% interval    usable")
    rows = train_live_models(raw_dir, folder, config)
    for row in rows:
        interval = f"{row.mcc_low:5.2f} to {row.mcc_high:4.2f}"
        usable = "no" if find_objection(row.model, row.noise, rows) else "yes"
        print(f"{row.model:<18}{row.noise:>6.1%}{row.mcc:>7.2f}  {interval}   {usable}")
    logger.info("Live models written to %s", folder)


def open_webcam(config: Config, video_path: Path | None = None) -> WebcamFeed:
    """Open the camera with the configured gaze estimator."""
    estimator = FaceLandmarkGazeEstimator(
        PROJECT_ROOT / config.get("webcam.face_model"),
        config.get("webcam.min_eye_openness"),
        PoseFit(config.get("webcam.pose_fit")),
        GazeModel(config.get("webcam.gaze_model")),
    )
    size = tuple(config.get("webcam.frame_size_px"))
    webcam = Webcam(config.get("webcam.camera"), size, config.get("webcam.target_fps"))
    return WebcamFeed(webcam, estimator, video_path=video_path)


def camera_check(config: Config, seconds: float) -> None:
    """Measure camera and gaze estimation without window, calibration or recording."""
    feed = open_webcam(config)
    observations = []
    try:
        name = feed.describe()["camera"]
        print(f"{name} is on for {seconds:.0f} seconds. Look at the screen. Nothing is recorded.")
        meter = ResourceMeter()
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            time.sleep(0.05)
            observations += feed.poll()
        resources, camera = meter.read(), feed.describe()
    finally:
        feed.close()
    if len(observations) < 3:
        raise OSError("The camera delivered no images")
    valid = [o.sample.valid for o in observations]
    result = {
        "camera": camera,
        "rate": vars(summarize_rate([o.sample.timestamp_s for o in observations])),
        "gaze_latency_ms": summarize_latency([o.gaze_latency_s * 1000 for o in observations]),
        "tracking_available": sum(valid) / len(valid),
        "resources": resources,
    }
    print(json.dumps(result, indent=2))


def record_session(
    config: Config,
    run: Callable[[SessionRunner], None],
    live_models: Path | None,
    simulate: bool,
    reuse_calibration: bool = False,
) -> Path:
    """Open the camera, or simulated gaze, and a window, and record what ``run`` does with them.

    Returns:
        Folder of the recording, which is incomplete if the user stopped the session.
    """
    recordings = PROJECT_ROOT / config.get("realtime.recordings")
    screen = read_screen_info()
    with SessionWriter(recordings) as writer:
        feed: GazeFeed
        if simulate:
            feed = SimulatedFeed(time.perf_counter)
        else:
            record = config.get("webcam.record_video")
            feed = open_webcam(config, writer.folder / "video.mp4" if record else None)
        display = None
        try:
            display = OpenCvDisplay(screen.size_px)
            runner = SessionRunner(
                config,
                feed,
                display,
                writer,
                screen,
                live_models,
                recordings / f"calibration_{feed.source}.json",
                reuse_calibration,
            )
            run(runner)
        except SessionCancelled:
            logger.info("Stopped by the user")
        finally:
            if display is not None:
                display.close()
            feed.close()
    return writer.folder


def run_realtime(config: Config, args: argparse.Namespace) -> None:
    """Run the webcam application, or the same application with simulated gaze."""
    if args.hide_feedback:
        config = config.with_value("realtime.show_feedback", False)
    live_models = PROJECT_ROOT / config.get("realtime.live_models")
    load_validation(live_models, config)  # fail early
    duration = args.duration or config.get("stimulus.duration_s")
    plans = [
        TrialPlan(create_stimulus(config, shape, args.speed), duration, args.n_back)
        for shape in args.trajectories
    ]
    folder = record_session(
        config, lambda r: r.run(plans), live_models, args.simulate, args.reuse_calibration
    )
    show_session(folder)


def run_gaze_check(config: Config, args: argparse.Namespace) -> None:
    """Measure how well the gaze follows a target, in a new recording or in older ones together."""
    folders = args.session
    if folders is None:
        plans = plan_gaze_check(config)
        config = config.with_value("realtime.show_feedback", False)
        folders = [record_session(config, lambda r: r.check_gaze(plans), None, args.simulate)]
    check = evaluate_gaze_check([read_session(folder) for folder in folders])
    path = folders[-1] / "gaze_quality.json"
    path.write_text(json.dumps(asdict(check), indent=2), encoding="utf-8")
    print(format_gaze_check(check))
    logger.info("Result saved in %s", path)


def run_speech_check(config: Config, args: argparse.Namespace) -> None:
    """Measure how far speaking moves the gaze point, in a new recording or in an older one."""
    folder = args.session
    if folder is None:
        periods = plan_speech_check(config)
        folder = record_session(config, lambda r: r.check_speech(periods), None, args.simulate)
    check = evaluate_speech_check(read_session(folder))
    path = folder / "speech_check.json"
    path.write_text(json.dumps(asdict(check), indent=2), encoding="utf-8")
    print(format_speech_check(check))
    logger.info("Result saved in %s", path)


def show_session(folder: Path) -> None:
    """Print the performance of a session and store it next to the recording."""
    session = read_session(folder)
    if session.trials.empty:
        logger.info("No complete trial in %s", folder)
        return
    summary = summarize_session(session)
    path = folder / "performance.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(format_summary(summary))
    logger.info("Session saved in %s", folder)


def replay_session(config: Config, folder: Path) -> None:
    """Run a recording through the models again and compare the decisions."""
    session = read_session(folder)
    decisions = replay(session, PROJECT_ROOT / config.get("realtime.live_models"))
    differences = count_differences(session.predictions, decisions)
    print(f"Source: {session.info['source']}")
    print(decisions.groupby(["trial_id", "model", "level"], dropna=False).size().to_string())
    print(f"{len(decisions)} decisions, {differences} differ from the recording")


def target_speed(text: str) -> str:
    """Check a target speed from the command line."""
    if text not in ("slow", "fast"):
        try:
            valid = 0 < float(text) < float("inf")
        except ValueError:
            valid = False
        if not valid:
            raise argparse.ArgumentTypeError("must be slow, fast or a positive number")
    return text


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
    commands.add_parser("diagnose", help="run control experiments and sensitivity checks")
    commands.add_parser("report", help="write tables and figures from saved results")
    commands.add_parser("simulate-study", help="estimate how the webcam study could turn out")
    commands.add_parser("download-face-model", help="fetch the face model (4 MB)")
    commands.add_parser("train-live", help="prepare the models for webcam gaze")
    check = commands.add_parser("camera-check", help="measure the camera, records nothing")
    check.add_argument("--seconds", type=float, default=20)
    live = commands.add_parser("realtime", help="run the webcam application")
    shapes = ("circular", "rectangular", "sinusoidal")
    live.add_argument("--trajectories", nargs="+", choices=shapes, default=["circular"])
    live.add_argument(
        "--speed", type=target_speed, default="slow", help="slow, fast or pixels per second"
    )
    live.add_argument("--duration", type=float, help="seconds per trial")
    live.add_argument(
        "--n-back", type=int, choices=range(4), help="secondary task really done, stored as label"
    )
    live.add_argument("--reuse-calibration", action="store_true")
    live.add_argument("--hide-feedback", action="store_true", help="show only the target")
    live.add_argument("--simulate", action="store_true", help="invented gaze instead of the camera")
    quality = commands.add_parser(
        "gaze-quality", help="measure how well the gaze follows a target (3 minutes)"
    )
    quality.add_argument(
        "--session", type=Path, nargs="+", help="evaluate these recordings together, make no new one"
    )
    quality.add_argument("--simulate", action="store_true", help="invented gaze, not a person")
    speech = commands.add_parser(
        "speech-check", help="measure how far speaking moves the gaze point (5 minutes)"
    )
    speech.add_argument("--session", type=Path, help="evaluate this recording, make no new one")
    speech.add_argument("--simulate", action="store_true", help="invented gaze, never speaks")
    for name, text in (("replay", "run a recording again"), ("performance", "show its figures")):
        command = commands.add_parser(name, help=text)
        command.add_argument("session", type=Path)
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
        elif args.command == "diagnose":
            diagnose(config)
        elif args.command == "report":
            report(config)
        elif args.command == "simulate-study":
            simulate_study(config)
        elif args.command == "download-face-model":
            fetch_face_model(config)
        elif args.command == "train-live":
            train_live(config)
        elif args.command == "camera-check":
            camera_check(config, args.seconds)
        elif args.command == "gaze-quality":
            run_gaze_check(config, args)
        elif args.command == "speech-check":
            run_speech_check(config, args)
        elif args.command == "replay":
            replay_session(config, args.session)
        elif args.command == "performance":
            show_session(args.session)
        else:
            run_realtime(config, args)
    except (ConfigError, LiveModelError, CalibrationError, SessionError) as error:
        logger.error("%s", error)
        return 1
    except OSError as error:
        logger.error("%s: %s", type(error).__name__, error)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
