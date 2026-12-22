# Phase 2 roadmap

## Phase 2A: offline reproduction (done)

| Milestone | Result |
|---|---|
| M0. Assumptions | Listed in the [paper analysis](paper_analysis.md#6-paper-or-assumption) |
| M1. Data | 357 trials from 17 participants, recovered from Software Heritage and verified |
| M2. Kosch model | Reproduced: MCC 0.28, paper 0.26 |
| M3. Kalman model | Approximately reproduced: MCC 0.29, paper 0.30 |
| M4. B-spline models | Partly reproduced: MCC 0.27 and 0.24, paper 0.29 and 0.36 |

[Results](results.md) explains the differences and the cues in the dataset that inflate the scores.

## Before Phase 2B

- Ask the authors about segment length, trial decision and the origin of the thresholds
  ([list](results.md#still-unresolved)).
- The adaptive B-spline model is the paper's choice for real time. Here the Kalman model did better in the
  slow conditions, which are free of the known cues. Decide which one the application uses.

Phase 2B consists of M5 and M6 and has not started.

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
