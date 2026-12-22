# Architecture

## Data flow

```mermaid
flowchart LR
  subgraph offline [Offline experiments]
    SWH[(Software Heritage)] --> DL[download] --> RAW[(data/raw)] --> LOAD[loader] --> PRE[preprocessing]
    PRE --> CV[leave one participant out]
    CV --> EXP[experiments] --> MET[metrics] --> RES[(results)] --> REP[report, figures] --> DOC[(docs/results)]
    DIA[diagnostics] --> EXP
  end

  subgraph models [Models: same code in both paths]
    KOSCH[kosch<br/>needs target]
    KF[kalman]
    BS[bspline]
    ABS[bspline_adaptive]
  end

  subgraph live [Webcam application]
    CAM[webcam] --> GAZE[gaze_estimation] --> CAL[calibration]
    CAL --> MON[WorkloadMonitor<br/>window, majority vote,<br/>green, red or gray] --> VIEW[dashboard]
  end

  EXP <--> KOSCH & KF & BS & ABS
  MON <--> KF & BS & ABS
```

`kosch` has no arrow from the webcam side. It needs the stimulus position, which is unknown there, and
`WorkloadMonitor` rejects it.

## Inside the models

```mermaid
flowchart LR
  G[Gaze] --> N[Min-max scaling by target] --> D1[Distance to target] --> MA[Moving average, 1 s] --> S1[Linear SVM]
  T[Target] --> N
  G --> K[Kalman filter] --> D2[Distance to prediction] --> ST[Mean, std, IQR] --> S2[SVM, trained with SMOTE]
  G --> B[Cubic B-spline per axis] --> D3[Mean deviation] --> F[Fixed threshold]
  B --> C[Correlation of x and y] --> A[Adaptive threshold]
  D3 --> A
```

## Modules

| Module | Responsibility |
|---|---|
| `src/contracts.py` | Data types passed between modules, with validation |
| `src/config.py` | Reads the configuration and refuses to hand out unresolved values |
| `src/data/download.py` | Fetches the archived dataset and verifies every file |
| `src/data/loader.py` | The only module that knows the raw file format; dataset quality report |
| `src/data/preprocessing.py` | Dataset variants, trimming, lost samples, normalization |
| `src/features/gaze_features.py` | Distance signal, moving average, statistics |
| `src/features/trajectory_features.py` | Segmentation, correlation between axes |
| `src/models/classifier.py` | `WorkloadEstimator` interface, SVM, threshold decisions |
| `src/models/kosch_baseline.py` | Kosch model |
| `src/models/kalman_filter.py` | Kalman filter and the model built on it |
| `src/models/bspline.py` | Spline fit, fixed-threshold and adaptive models |
| `src/models/__init__.py` | Model registry used by the command line |
| `src/evaluation/cross_validation.py` | Splits by participant |
| `src/evaluation/metrics.py` | Metrics and the majority baseline |
| `src/evaluation/experiments.py` | Runs both of the paper's protocols, compares models, saves results |
| `src/evaluation/diagnostics.py` | Control experiments and sensitivity checks |
| `src/evaluation/report.py` | Result tables next to the published scores |
| `src/eye_tracking/webcam.py` | Camera access |
| `src/eye_tracking/gaze_estimation.py` | Frame to gaze point, in camera pixels |
| `src/eye_tracking/calibration.py` | Camera pixels to screen coordinates |
| `src/realtime.py` | Smoothing, sliding window, majority vote, indicator state |
| `src/visualization/figures.py` | Result figures |
| `src/visualization/dashboard.py` | Live overlay |
| `src/main.py` | Command line entry point |

## Rules

`tests/test_architecture.py` enforces the first two.

1. Research code (`contracts`, `config`, `data`, `features`, `models`, `evaluation`) never imports the
   webcam, display or real-time modules.
2. `src/realtime.py` never imports the camera or the display, so it can be tested with recorded gaze.
3. Gaze always carries its `CoordinateSpace`. Camera pixels must be calibrated before a model sees them.
4. Durations are configured in seconds, because the dataset and the webcam have different sampling rates.
5. A value missing from the paper stays `null` until it has a source or is marked as an assumption.
6. A model splits its work into `extract_features`, which sees one trial and learns nothing, and
   `fit_features`, which learns and only receives the training fold. Scaling, SMOTE and thresholds belong to
   the second part. Features can then be computed once and shared by all folds without leaking anything.

## Changes to the requested structure

| Change | Reason |
|---|---|
| Added `src/contracts.py` | The offline and webcam paths need one definition of gaze, trials and labels |
| Added `src/config.py` | Central parameters need one reader, and missing values must stop the run |
| Added `src/realtime.py` | The paper's sliding window and majority vote are neither eye tracking nor display |
| Added `docs/` | Paper analysis, architecture and roadmap are deliverables |
| Added `results/` | Generated output stays apart from input data and out of git. Final tables and figures are in `docs/results/` |
| Added `pytest.ini` | Lets tests import `src` without installing the project |
| `kalman_filter.py` and `bspline.py` hold signal processing *and* the model on top | Each paper method can be read in one file |
| No module for federated learning | The paper reports no experiment for it. It can later wrap `WorkloadEstimator` |

## Dependencies

| Package | Used for | Why this one |
|---|---|---|
| numpy | Arrays | Base of everything else |
| scipy | B-splines, Pearson correlation, ANOVA, Tukey HSD | Tested implementations of what the paper uses |
| scikit-learn | Linear SVM, group splits, metrics | Kosch et al. used it too |
| imbalanced-learn | SMOTE | The Kalman model needs it, and its pipeline keeps SMOTE inside the training folds |
| matplotlib | Figures | Enough for static result plots |
| PyYAML | Configuration | YAML allows comments, needed to record sources |
| pytest | Tests | Standard |
| pandas | Raw files, prediction tables | Reads 850 MB of text in seconds, and tolerates the irregular files |
| certifi | Dataset download | Python from python.org has no root certificates by default |
| threadpoolctl | Parallel experiments | Already installed with scikit-learn |

Left out: a Kalman filter package (a small linear filter is easier to check when written out), and any deep
learning framework (the paper needs none).
The webcam packages are discussed in the [roadmap](roadmap.md), milestone M5.
