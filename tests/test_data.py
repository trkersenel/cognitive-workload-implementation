"""Loader and preprocessing, tested on synthetic files that mimic the raw format."""

import gzip
import hashlib

import numpy as np
import pytest

from src.contracts import (
    CoordinateSpace,
    GazeSegment,
    TargetSpeed,
    TrajectoryType,
    WorkloadLevel,
)
from src.data import download
from src.data.loader import (
    Clock,
    DatasetError,
    build_dataset_report,
    load_dataset,
    read_recording,
    read_recording_order,
)
from src.data.preprocessing import (
    MissingSamples,
    Variant,
    fill_missing,
    minmax_normalize,
    preprocess,
    read_variant,
    trim,
)

N = 60


def row(index, x, y, separator="\t", time_us=None):
    fields = [""] * 50
    fields[0] = "" if time_us == "" else str(4000 * index if time_us is None else time_us)
    fields[1:3] = ["SMP", "1"]
    fields[21:25] = [f"{x}", f"{y}", f"{x}", f"{y}"]
    return separator.join(fields)


def target_path(n=N + 5):
    return np.column_stack([np.linspace(100, 900, n), 300 + 100 * np.sin(np.arange(n) / 5)])


@pytest.fixture
def raw_dir(tmp_path):
    """Two participants with one low and one high workload trial. Gaze equals the target + 10 px."""
    truth = tmp_path / "data" / "groundtruth"
    truth.mkdir(parents=True)
    for shape in ("Circle", "Rect", "Sine"):
        for speed in ("Slow", "Fast"):
            np.savetxt(truth / f"{shape}_Groundtruth_{speed}.csv", target_path(), delimiter=",")
    for participant in (1, 2):
        folder = tmp_path / "data" / f"p{participant}"
        folder.mkdir()
        lines = [row(i, x + 10, y) for i, (x, y) in enumerate(target_path()[:N])]
        for name in ("c_0_s", "r_2_f"):
            (folder / f"{name}.txt").write_text("\n".join(lines) + "\n")
    return tmp_path


@pytest.fixture
def small_config(config):
    config._values["dataset"]["expected_trials"] = 4
    return config


def test_loader_reads_identity_labels_and_coordinates(raw_dir, small_config):
    trials = load_dataset(raw_dir, small_config, Clock.TIMESTAMPS)
    assert [(t.participant_id, t.n_back) for t in trials] == [(1, 0), (1, 2), (2, 0), (2, 2)]
    first, second = trials[:2]
    assert (first.trajectory, first.speed) == (TrajectoryType.CIRCULAR, TargetSpeed.SLOW)
    assert (second.trajectory, second.speed) == (TrajectoryType.RECTANGULAR, TargetSpeed.FAST)
    assert [t.workload for t in trials[:2]] == [WorkloadLevel.LOW, WorkloadLevel.HIGH]
    assert first.gaze.space is CoordinateSpace.SCREEN_PX
    np.testing.assert_allclose(first.gaze.xy - first.target_xy, [[10, 0]] * N, atol=1e-9)


def test_loader_reads_comma_separated_files(raw_dir):
    path = raw_dir / "data" / "p1" / "c_0_s.txt"
    expected = read_recording(path).left_xy
    path.write_text(path.read_text().replace("\t", ","))
    np.testing.assert_array_equal(read_recording(path).left_xy, expected)


def test_tracker_zeros_and_blank_rows_become_missing(raw_dir):
    path = raw_dir / "data" / "p1" / "c_0_s.txt"
    lines = path.read_text().splitlines()
    lines[5] = row(5, 0, 0)
    lines[-1] = row(N - 1, 0, 0, time_us="")
    path.write_text("\n".join(lines))
    recording = read_recording(path)
    assert list(np.flatnonzero(np.isnan(recording.left_xy).any(axis=1))) == [5, N - 1]
    assert np.isnan(recording.timestamps_us[-1])


def test_timestamps_undo_the_shift_after_skipped_samples(raw_dir, small_config):
    path = raw_dir / "data" / "p1" / "c_0_s.txt"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:20] + lines[30:]))
    by_row, by_time = (load_dataset(raw_dir, small_config, clock)[0] for clock in Clock)
    after = slice(35, 45)
    assert not np.allclose(by_row.gaze.xy[after] - by_row.target_xy[after], [10, 0])
    offset = by_time.gaze.xy[after] - by_time.target_xy[after]
    np.testing.assert_allclose(offset, [[10, 0]] * 10, atol=1e-9)
    assert np.isnan(by_time.gaze.xy[20:30]).all()


def test_excluded_participants_are_left_out(raw_dir, small_config):
    small_config._values["dataset"].update(excluded_participants=[2], expected_trials=2)
    assert {t.participant_id for t in load_dataset(raw_dir, small_config, Clock.ROWS)} == {1}
    everyone = load_dataset(raw_dir, small_config, Clock.ROWS, include_excluded=True)
    assert {t.participant_id for t in everyone} == {1, 2}


def test_incomplete_dataset_is_rejected(raw_dir, small_config):
    (raw_dir / "data" / "p2" / "c_0_s.txt").unlink()
    with pytest.raises(DatasetError, match="Expected 4 trials, found 3"):
        load_dataset(raw_dir, small_config, Clock.ROWS)


def test_malformed_file_is_rejected(raw_dir, small_config):
    (raw_dir / "data" / "p1" / "c_0_s.txt").write_text("not\tgaze\n")
    with pytest.raises(DatasetError, match="c_0_s"):
        load_dataset(raw_dir, small_config, Clock.ROWS)


def test_recording_order_comes_from_the_timestamps(tmp_path, config):
    folder = tmp_path / "data" / "p1"
    folder.mkdir(parents=True)
    starts = {"c_2_s": 5_000_000, "c_0_s": 1_000_000, "c_1_f": 90_000_000, "r_3_f": 70, "r_0_s": 9}
    for name, start in starts.items():
        lines = [row(i, 1, 1, time_us=start + 4000 * i) for i in range(3)]
        (folder / f"{name}.txt").write_text("\n".join(lines))
    order = read_recording_order(tmp_path, config)
    positions = {(t.trajectory, t.speed, t.n_back): t.position for t in order.itertuples()}
    assert positions == {
        ("circular", "slow", 0): 1,
        ("circular", "slow", 2): 2,
        ("circular", "fast", 1): 3,
        ("rectangular", "slow", 0): 1,
        ("rectangular", "fast", 3): 2,
    }
    (folder / "c_0_s.txt").write_text("no timestamp")
    with pytest.raises(DatasetError, match="c_0_s"):
        read_recording_order(tmp_path, config)


def test_missing_dataset_explains_what_to_do(tmp_path, small_config):
    with pytest.raises(FileNotFoundError, match="src.main download"):
        load_dataset(tmp_path, small_config, Clock.ROWS)


def test_report_describes_problems(raw_dir, small_config):
    path = raw_dir / "data" / "p1" / "c_0_s.txt"
    lines = path.read_text().splitlines()
    path.write_text("\n".join(lines[:-6] + [row(N, 0, 0, time_us="")] * 6))
    trials = load_dataset(raw_dir, small_config, Clock.TIMESTAMPS, include_excluded=True)
    report = build_dataset_report(raw_dir, small_config, trials)
    assert len(report) == 4
    damaged = report.iloc[0]
    assert damaged["rows_without_timestamp"] == 6
    assert damaged["lost_share"] == pytest.approx(0.1)
    assert damaged["trailing_loss_s"] == pytest.approx(6 / 250)
    assert report["median_distance_px"].to_numpy() == pytest.approx(10)


# --- download ---


def test_download_verifies_content_and_resumes(tmp_path, monkeypatch):
    content = b"gaze"
    sha1 = hashlib.sha1(content).hexdigest()
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"path,size_bytes,sha1\ndata/p1/a.txt,4,{sha1}\n")

    class Response:
        def __init__(self, body):
            self.body = body

        def __enter__(self):
            return self

        def __exit__(self, *_):
            return None

        def read(self):
            return self.body

    served = {"body": gzip.compress(b"changed")}
    monkeypatch.setattr(
        download.urllib.request, "urlopen", lambda *a, **k: Response(served["body"])
    )
    with pytest.raises(OSError, match="Checksum"):
        download.download_dataset(manifest, tmp_path / "raw")
    assert not (tmp_path / "raw" / "data" / "p1" / "a.txt").exists()
    served["body"] = gzip.compress(content)
    assert download.download_dataset(manifest, tmp_path / "raw") == 1
    assert (tmp_path / "raw" / "data" / "p1" / "a.txt").read_bytes() == content
    assert download.download_dataset(manifest, tmp_path / "raw") == 0


def test_manifest_lists_the_whole_dataset(config):
    from src.config import PROJECT_ROOT

    entries = download.read_manifest(PROJECT_ROOT / config.get("paths.manifest"))
    assert sum("/groundtruth/" in e.path for e in entries) == 6
    assert sum(e.path.startswith("data/p") for e in entries) == 20 * 21
    assert len({e.path for e in entries}) == len(entries)


# --- preprocessing ---


def test_trimming_leaves_the_papers_6000_samples(make_trials):
    trial = make_trials(participants=1, n_samples=6500)[0]
    trimmed = trim(trial, onset_s=2.0, ending_s=0.0)
    assert len(trimmed.gaze) == 6000
    np.testing.assert_array_equal(trimmed.gaze.xy, trial.gaze.xy[500:])
    np.testing.assert_array_equal(trimmed.target_xy, trial.target_xy[500:])
    assert len(trim(trial, 2.0, 2.0).gaze) == 5500
    with pytest.raises(ValueError):
        trim(trial, 20.0, 10.0)


def gappy_gaze():
    xy = np.column_stack([np.arange(6.0), 10 * np.arange(6.0)]) + 1
    xy[[0, 2, 3]] = np.nan
    return GazeSegment(np.arange(6) / 250, xy, CoordinateSpace.SCREEN_PX)


def test_missing_samples_can_stay_zero_or_be_interpolated():
    zero = fill_missing(gappy_gaze(), MissingSamples.ZERO).xy
    np.testing.assert_array_equal(zero[[0, 2, 3]], np.zeros((3, 2)))
    linear = fill_missing(gappy_gaze(), MissingSamples.INTERPOLATE).xy
    np.testing.assert_allclose(linear[2:4], [[3, 21], [4, 31]])
    np.testing.assert_allclose(linear[0], linear[1])


def test_a_recording_without_any_gaze_is_rejected():
    gaze = GazeSegment(np.arange(3) / 250, np.full((3, 2), np.nan), CoordinateSpace.SCREEN_PX)
    with pytest.raises(ValueError, match="lost the eyes"):
        fill_missing(gaze, MissingSamples.INTERPOLATE)


def test_gaze_is_scaled_with_the_parameters_of_the_target():
    target = np.array([[100.0, 50.0], [300.0, 150.0]])
    np.testing.assert_allclose(minmax_normalize(target, target), [[0, 0], [1, 1]])
    np.testing.assert_allclose(
        minmax_normalize(np.array([[200.0, 50.0], [500.0, 0.0]]), target), [[0.5, 0], [2, -0.5]]
    )
    with pytest.raises(ValueError):
        minmax_normalize(target, np.ones((2, 2)))


def test_preprocessing_keeps_identity_and_does_not_change_its_input(make_trials):
    trials = make_trials(participants=2)
    before = trials[0].gaze.xy.copy()
    variant = Variant("test", Clock.ROWS, MissingSamples.ZERO, 2.0, 0.0)
    processed = preprocess(trials, variant)
    identity = [(t.participant_id, t.trajectory, t.speed, t.n_back, t.workload) for t in trials]
    assert identity == [
        (t.participant_id, t.trajectory, t.speed, t.n_back, t.workload) for t in processed
    ]
    np.testing.assert_array_equal(trials[0].gaze.xy, before)


def test_variants_are_defined(config):
    published, controlled = (read_variant(n, config) for n in ("as_published", "controlled"))
    assert published.clock is Clock.ROWS and published.discard_ending_s == 0
    assert controlled.missing_samples is MissingSamples.INTERPOLATE
