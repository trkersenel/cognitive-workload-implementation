# Phase 2 roadmap

Each milestone ends with passing tests and a commit. Do them in order, with one exception: M5 does not need
the dataset, so it can start while the blocker below is being solved.

## Blocker

**The dataset is gone from its published address** (`github.com/tkosch/your-eyes-tell`), so nothing can be
reproduced yet. Ask Thomas Kosch, or the authors of the reference paper, who downloaded it in September
2025. Without it only M0 and M5 can be done; synthetic signals can test code but never replace results.

## M0. Agree on assumptions

The paper leaves 26 parameters open ([list](paper_analysis.md#6-open-questions)).

- Choose a value or a search range for each and mark it `ASSUMPTION` in `configs/config.yaml`.
- Choose searched values inside the training folds only.

**Done when** no `null` is left, or each remaining one belongs to a later milestone.

## M1. Data

- Implement `loader.py` for the real file format, then `preprocessing.py`.
- Look at the raw signals in a notebook before modelling.

**Done when** loading yields 357 trials from 17 participants with 6000 usable samples each, or every
deviation is explained.

## M2. Evaluation and Kosch model

- Implement `metrics.py`, `cross_validation.py`, `experiments.py`, then `kosch_baseline.py`.
- Test that no participant appears in both training and test data.
- Run both protocols: one model per trajectory and speed, and one model for all trials.
- Report the majority baseline next to every result.

**Done when** the results can be compared with Table 1 and with the Kosch row of Table 2 (accuracy 0.82,
MCC 0.26), and any gap is explained.

## M3. Kalman filter model

- Test the filter on synthetic paths with known noise first, then implement the model.
- Test that SMOTE never sees a held-out participant.

**Done when** the result can be compared with the paper's (accuracy 0.68, MCC 0.30).

## M4. B-spline models

- Implement the spline fit, the fixed threshold, then the adaptive threshold.
- Report the paper's thresholds and thresholds chosen inside each training fold separately.
- Test the speed confound: train the same features to predict target speed instead of workload. If that
  works well, the scores on fast trajectories need a warning.
- Compare r with |r| for choosing the threshold.
- Run the ANOVA and Tukey HSD across all four models.
- Measure the time per segment on the M1 (the paper reports about 2 ms).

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

Federated learning, multi-level workload and other movement shapes, which this phase leaves out. Each needs its own decision.
