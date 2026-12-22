# Phase 2 roadmap

Each milestone ends with passing tests and a commit. Do them in order, with one exception: M5 does not need
the dataset, so it can start while the blockers below are being solved.

## Blockers

| Blocker | Effect | What would solve it |
|---|---|---|
| Full text of the reference paper not read | The `null` parameters in the configuration stay unresolved | Save the PDF from [MDPI](https://www.mdpi.com/2504-2289/9/11/288) in a browser |
| Dataset gone from its published address | No reproduction possible | Ask Thomas Kosch or the paper's authors for a copy |

## M0. Close the gaps

- Check every [E] and [?] in [paper_analysis.md](paper_analysis.md) against the PDF.
- Fill in `configs/config.yaml` with the source of each value.
- List what the paper itself leaves open and agree on an assumption for each.

**Done when** every `null` has a value with a source, or an agreed assumption.

## M1. Data

- Implement `loader.py` for the real file format, then `preprocessing.py`.
- Look at the raw signals in a notebook before modelling.

**Done when** loading yields 357 trials from 17 participants with 6000 usable samples each, or every
deviation is explained.

## M2. Evaluation and Kosch model

- Implement `metrics.py`, `cross_validation.py`, `experiments.py`, then `kosch_baseline.py`.
- Test that no participant appears in both training and test data.
- Report the majority baseline next to every result.

**Done when** the result can be compared with the paper's (accuracy 0.82, F1 0.90, MCC 0.26) and any gap
is explained.

## M3. Kalman filter model

- Test the filter on synthetic paths with known noise first, then implement the model.

**Done when** the result can be compared with the paper's (F1 0.77, MCC 0.30).

## M4. B-spline models

- Implement the spline fit, the fixed threshold, then the adaptive threshold.
- Report the paper's thresholds and thresholds chosen inside each training fold separately.
- Test the speed confound: train the same features to predict target speed instead of workload. If that
  works well, the scores on fast trajectories need a warning.
- Measure the time per segment on the M1.

**Done when** the results can be compared with the paper's (MCC 0.29 fixed, 0.36 adaptive).

## M5. Webcam gaze

`gazetimation` 0.2.3 calls `mp.solutions.face_mesh`. The MediaPipe wheels for 0.10.30, 0.10.35 and
1.5.0 no longer contain it. Version 0.10.21 does, but it supports only Python 3.9 to 3.12 and needs numpy below 2.
Two ways out:

| Option | For | Against |
|---|---|---|
| **A.** Current MediaPipe finds the landmarks, gazetimation's `calculate_head_eye_poses` computes gaze | No virtual environment, supported packages | Needs a small adapter; must be compared with the original |
| **B.** gazetimation with MediaPipe 0.10.21 on Python 3.11 | Runs the library as published | Needs a virtual environment, since numpy below 2 conflicts with the research packages |

Recommendation: A, and fall back to B if the outputs differ. Neither has been tried yet. Both pull in
`opencv-python` and `opencv-contrib-python`, which install into the same folder, so only one should stay.

- Implement capture, gaze estimation and calibration.
- Measure frame rate, gaze error in screen units and lost samples.

**Done when** those three numbers are known on the MacBook Air.

## M6. Real-time application

- Implement `WorkloadMonitor` and a simple overlay.
- Replay dataset trials through the monitor at 250 Hz and resampled to 30 Hz, to separate the effect of the
  sampling rate from the effect of the webcam.
- State clearly in the interface that the estimate is experimental.

**Done when** it runs at a stable frame rate and the change from 250 to 30 Hz is quantified.

## Later

Federated learning, multi-level workload and other movement shapes. Each needs its own decision.
