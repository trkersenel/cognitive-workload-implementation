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

## Phase 2B: webcam application (done)

| Milestone | Result |
|---|---|
| M5. Webcam gaze | Runs at 30 frames per second with a real camera. With a person who keeps the head in place, the gaze is 47 mm away from the target (median) and follows 87% of its horizontal, but only 29% of its vertical movement. The paper's `gazetimation` is the default, three alternatives can be chosen |
| M6. Real-time application | 30 frames per second, 0.8 ms per decision. Going from whole trials at 250 Hz to 8 s windows at 30 Hz lowers the Kalman model's MCC from 0.30 to 0.27, and simulated webcam noise of 2% to 0.23 |

[Webcam application](webcam.md) has the details. `gazetimation` was ported instead of installed, because it does
not run with current packages.

## Phase 2C: experimental validation (started)

An experiment with a real memory task and people the models have never seen has to show whether the workload estimates
are right. The [plan](phase_2c_plan.md) has the protocol, ten steps with tests and acceptance criteria, and the risks.

| Step | Result |
|---|---|
| 1. Correct the reports | Done. In the dataset, low workload trials were always silent and always came first ([details](results.md#speaking-and-the-first-trial)). `simulate-study` repeats the [numbers behind the plan](results/study_simulation.md) |
| 2. Speech check | Done. The paper's gaze calculation fails: when a person speaks, its gaze point leaves the screen. `head_compensated`, an addition of this project, passes with 17 mm per spoken digit, just below the [limit](phase_2c_plan.md#2-speech-check-done) of 18 mm ([result](webcam.md#result-of-the-speech-check)) |
| 3. Steadier vertical gaze | Built and recorded on the first of two days. Only `head_compensated` reaches the goal so far: it follows 92% of the vertical movement, with an error of 2.2 degrees after the trials ([result](webcam.md#result-of-the-gaze-check-first-of-two-days)). The second day is missing |

## Open

- Ask the authors about segment length, trial decision and the origin of the thresholds
  ([list](results.md#still-unresolved)).

## Later

Federated learning, multi-level workload and other movement shapes, which this phase leaves out. Each needs its own decision.
