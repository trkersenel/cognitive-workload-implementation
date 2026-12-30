# Real-Time Cognitive Workload Estimation from Eye Movements

A Python reproduction of the methods in
[*Your Eyes Under Pressure: Real-Time Estimation of Cognitive Load with Smooth Pursuit Tracking*](https://doi.org/10.3390/bdcc9110288)
(Dell'Acqua et al., 2025). When people follow a moving target with their eyes, mental effort makes the
movement less smooth. The paper classifies workload as low or high from that deviation.

> **Status:** The offline reproduction (Phase 2A) and the webcam application (Phase 2B) are implemented. The
> webcam application runs in real time. Whether its workload estimate is right is not known yet. An
> [experiment](docs/phase_2c_plan.md) has to find out (Phase 2C). Its first checks show that the paper's gaze
> calculation fails when a person speaks, and that an alternative holds.

## Results

One model for all 357 trials of the public dataset, each participant held out once:

| Model | MCC, paper | MCC, here | Accuracy, paper | Accuracy, here |
|---|---|---|---|---|
| Kosch | 0.26 | 0.28 | 0.82 | 0.83 |
| Kalman | 0.30 | 0.29 | 0.68 | 0.62 |
| B-spline | 0.29 | 0.27 | 0.68 | 0.42 |
| B-spline adaptive | 0.36 | 0.24 | 0.75 | 0.40 |
| Always "high" | | 0.00 | | 0.86 |

- The Kosch model is reproduced, also for each trajectory and speed. The Kalman model comes close. The
  B-spline models do not reach the published accuracy, because the paper leaves out the segment length and
  the rule that turns segments into a trial decision.
- **Read the scores with care.** Four properties of the dataset reveal the label without measuring workload.
  The tracker often loses the eyes at the end of high workload trials, and all fast trials are high workload
  trials. A rule that never looks at a gaze position reaches MCC 0.31. Low workload trials were also always
  silent and always the first of a session, which no control can separate from workload.

[Full results and explanations](docs/results.md)

![MCC of every model, compared with the paper](docs/results/model_comparison.png)

## Models

| Name | Method | Needs the target position |
|---|---|---|
| `kosch` | Distance to the target, 1 s moving average, linear SVM (Kosch et al., 2018) | Yes |
| `kalman` | Distance to a Kalman filter prediction, mean, std and IQR, SMOTE, linear SVM | No |
| `bspline` | Mean distance to a cubic B-spline fitted to each second of gaze, fixed threshold | No |
| `bspline_adaptive` | Same, with a threshold chosen from the correlation of x and y | No |

In these experiments the last three still use the range of the target to scale the coordinates, as the
paper's preprocessing does. `normalization: screen` in the configuration removes that dependency.

## Setup

Developed and tested with Python 3.13 on a MacBook Air M1 with 8 GB of memory. No GPU is needed.

```bash
git clone https://github.com/trkersenel/cognitive-workload-implementation.git
cd cognitive-workload-implementation
python3.13 -m pip install -r requirements.txt
```

No virtual environment is needed with Python from python.org. Homebrew's Python blocks global installs, so
use the python.org version or create an environment there. If `opencv-python` is already installed, remove it
first: it and `opencv-contrib-python` write to the same folder.

## Reproduce the results

Run everything from the project folder:

```bash
python3.13 -m src.main download    # dataset, about 850 MB, verified file by file
python3.13 -m src.main validate    # quality report of all recordings
python3.13 -m src.main evaluate    # all models, both dataset variants, about 30 s
python3.13 -m src.main diagnose    # control experiments, about 90 s
python3.13 -m src.main report      # tables and figures in docs/results
python3.13 -m src.main simulate-study   # numbers behind the plan of Phase 2C, about 50 s
```

`evaluate --models kosch kalman` runs a selection, but `report` needs all models. All settings are in
[`configs/config.yaml`](configs/config.yaml), with the source of each value. `python3.13 -m src.main info`
lists any that have no value. Start the program with `-m src.main`; running `src/main.py` directly does
not work.

```bash
python3.13 -m pytest               # unit tests, and integration tests if the dataset is present
```

## Webcam application

Shows a moving target, estimates gaze from a normal laptop webcam at 30 frames per second, and classifies the
last 8 s about once per second: green for low, red for high, gray for uncertain.

```bash
python3.13 -m src.main download-face-model   # 4 MB
python3.13 -m src.main train-live            # prepares the models, about 70 s, needs the dataset
python3.13 -m src.main camera-check          # tests the camera, records nothing
python3.13 -m src.main realtime              # calibration and one trial
python3.13 -m src.main gaze-quality          # how well does the gaze follow a target? About 3 minutes
python3.13 -m src.main speech-check          # does speaking move the gaze point? About 5 minutes
```

Add `--simulate` to try it without a camera. Sessions are saved as CSV files with gaze coordinates and a few points
of the face. Video is never recorded unless the configuration asks for it.

**The estimate is weak.** Under simulated webcam conditions the best model, Kalman, reaches MCC 0.23 and
recognizes 51% of the high workload windows. Green does not mean that workload is low. The other models do
not work under these conditions, and the application says so instead of showing a result.

**The paper's gaze calculation does not survive speaking.** In a check with one person, its gaze point left the screen
once they spoke. `head_compensated`, an addition of this project, passed the same check. It can be chosen with
`webcam.gaze_model`, but is not the default, because the defaults follow the paper
([results](docs/webcam.md#result-of-the-speech-check)).

[Usage, performance, deviations from the paper and limitations](docs/webcam.md)

## Method

**Preprocessing.** The first 2 s of each trial are dropped, which leaves 6000 samples. Target and gaze are
scaled with the target's minimum and maximum. 0-back trials are low workload, all others high. Participants
9, 11 and 17 are excluded, as in the paper.

**Two dataset variants.** `as_published` keeps lost samples as zeros and matches gaze and target by row, the
literal reading of the paper. `controlled` interpolates lost samples, matches by timestamps and drops the
last 2 s, where signal loss reveals the label.

**Evaluation.** Leave one participant out, with one model per trajectory and speed (Table 1 of the paper) and
one model for all trials (Table 2). Scaling, SMOTE and fitted thresholds only ever see the training folds.

**From the paper or assumed?** The paper leaves out many settings. Each assumption was fixed before any score
was computed. The [paper analysis](docs/paper_analysis.md#6-paper-or-assumption) lists what comes from the
paper and what is assumed.

## Documentation

- [Results](docs/results.md): comparison with the paper, control experiments, unresolved questions
- [Webcam application](docs/webcam.md): usage, performance, deviations from the paper, limitations
- [Paper analysis](docs/paper_analysis.md): methods, assumptions, threats to validity
- [Architecture](docs/architecture.md): data flow, modules, dependencies, structural changes
- [Data](data/README.md): download, file format, data quality
- [Phase 2C plan](docs/phase_2c_plan.md): the experiment that has to show whether the estimates are right
- [Roadmap](docs/roadmap.md): what is done and what comes next

## Limits

- 17 participants and 51 low workload trials are few. Differences of a few hundredths in MCC mean nothing.
- The speed cue cannot be removed from the fast conditions, because the dataset has no fast trials without a
  secondary task. It also has no trials in which people speak without a memory task, so nobody can tell how
  much of a score comes from speaking.
- The dataset comes from a 250 Hz infrared eye tracker. Webcam gaze is slower and much less precise, so
  the scores in the table above do not apply to the webcam application.
- This is a research project, not a medical or safety device.

## References

- P. Dell'Acqua, M. Garofalo, F. La Rosa, M. Villari. Your Eyes Under Pressure. *Big Data and Cognitive
  Computing* 9(11), 288, 2025. [doi:10.3390/bdcc9110288](https://doi.org/10.3390/bdcc9110288)
- T. Kosch, M. Hassib, P. Woźniak, D. Buschek, F. Alt. Your Eyes Tell. *CHI 2018*.
  [doi:10.1145/3173574.3174010](https://doi.org/10.1145/3173574.3174010). Dataset under the MIT licence.
