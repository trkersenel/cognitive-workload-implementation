# Phase 2B: webcam application

The application shows a moving target, estimates where the user looks from webcam images, and runs the models
of Phase 2A on the result about once per second. It follows the paper's description: `gazetimation` on a
laptop webcam at 30 Hz, temporal smoothing, classification on sliding windows, a majority vote, and a green,
red or gray indicator.

**It runs with a real camera, but useful gaze from a real person has not been shown yet.** In the
[first recording](#first-recording-with-a-person) the gaze was too inaccurate for any workload estimate. The
correction made after it has only been tested in simulation. Every number below says how it was obtained.

- [Run it](#run-it)
- [How it works](#how-it-works)
- [Which models can be used](#which-models-can-be-used)
- [First recording with a person](#first-recording-with-a-person)
- [Performance](#performance)
- [Deviations from the paper](#deviations-from-the-paper)
- [Limitations](#limitations)

## Run it

After the [setup](../README.md#setup) and the dataset download:

```bash
python3.13 -m src.main download-face-model   # 4 MB, verified
python3.13 -m src.main train-live            # prepares the models, about 70 s
python3.13 -m src.main camera-check          # 20 s, no window, records nothing
python3.13 -m src.main realtime              # calibration and one circular trial
```

macOS asks for camera access the first time. If it does not, allow the terminal app under System Settings >
Privacy & Security > Camera and restart it.

**Which camera?** The Mac's built-in one. An iPhone nearby also appears as a camera and can take over OpenCV's
number 0, so the application selects by type and not by number. `camera-check` prints the name of the camera it
uses. To use another one, set `webcam.camera` to a part of its name.

| Option of `realtime` | Effect |
|---|---|
| `--trajectories circular rectangular sinusoidal` | Trials to run, in this order |
| `--speed slow` | `slow`, `fast` or pixels per second. The models only accept `slow` |
| `--duration 26` | Seconds per trial |
| `--n-back 2` | Secondary task that was really performed. Stored as the label, never predicted |
| `--reuse-calibration` | Uses the last calibration of the same camera and screen |
| `--hide-feedback` | Shows only the target. Use it for data collection, because feedback distracts |
| `--simulate` | Invented gaze instead of the camera, to try the software |

Keys: space continues, `R` repeats the calibration, Escape or `Q` quits.

`python3.13 -m src.main replay recordings/<session>` runs a recording through the models again and compares
all decisions. `python3.13 -m src.main performance recordings/<session>` prints its figures.

**Privacy.** Images stay in memory and are never sent anywhere. A session stores gaze coordinates, not
images, in `recordings/`, which git ignores. Raw video is only recorded with `webcam.record_video: true`.

## How it works

```mermaid
flowchart LR
  subgraph camera [Camera thread, 30 Hz]
    CAM[OpenCV frame<br/>+ timestamp] --> FACE[Face landmarks<br/>and head pose] --> ARROW[Line of sight<br/>millimetres]
  end
  subgraph main [Main thread, display rate]
    CAL[Calibration<br/>to screen] --> SYNC[Target at the<br/>time of the sample] --> WIN[8 s window] --> MOD[Models] --> VOTE[Majority of 5] --> IND[Indicator]
    STIM[Target drawn<br/>+ timestamp] --> SYNC
  end
  ARROW --> CAL
  SYNC --> CSV[(CSV files)]
  VOTE --> CSV
```

**Two threads.** Reading a frame blocks for up to 33 ms. With a single thread the target would only move at the
camera's rate. The queue between the threads holds gaze samples, never images. Only the camera thread releases
the camera: doing that during a read crashes OpenCV.

**Coordinates.** Five systems occur, and each `GazeSample` states its own:

| System | Unit | Used for |
|---|---|---|
| Camera image | Pixels of the image | Face landmarks, gaze arrow of `gazetimation` |
| Camera plane | Approximate millimetres from the camera | Head-compensated gaze, before calibration |
| Normalized | Fraction of the screen, (0, 0) top left, (1, 1) bottom right | Everything after calibration |
| Screen | Points of the display | Drawing only |
| Dataset screen | 1680 x 1050 pixels | Input of the models, as in training |

**Head movements.** People turn their head a little while looking at a point, and the eyes turn back by the same
amount. The application therefore computes the center of the eyeball from the head pose, and follows the line
through the iris to the plane of the screen. The result is the same whether the eyes or the head did the work.

**Calibration.** The user looks at 9 points. An affine or quadratic mapping is chosen by leaving out one point
at a time. Four *other* points then measure the error, in millimetres and degrees, and the noise. The result
is shown with the models it permits, and can be accepted or repeated. Above an error of 3 degrees (29 mm) no
workload is estimated. The limit is an assumption: a wrong but *constant* mapping hardly affects the Kalman model
(MCC 0.22 to 0.27 for errors up to 60 mm in a simulation), but a large error is a sign that the gaze depends on
something else than the eyes.

**Time.** Camera, display and models share one monotonic clock. The target position is stored for every drawn
image and interpolated at the time of each gaze sample. It is never extrapolated, and unknown if the display
stood still for more than 0.1 s.

**Windows.** 8 s long, moved by 1 s. Blinks are interpolated. The indicator turns gray if the camera or the
eyes are lost for more than 0.5 s, if fewer than 80% of a window are valid, if the features lie outside the range of the training
data, or if the votes are tied.

**Recording.** Each session has a folder with `session.json` (settings, calibration, models), `samples.csv`,
`stimulus.csv`, `trials.csv` and `predictions.csv`. Each sample also holds the head pose, the position of the iris
and the arrow of `gazetimation`, so both gaze calculations can be compared later on the same recording. A replay of a simulated session gave the same decision and
score for all of its 196 decisions.

## Which models can be used

A model trained on 250 Hz recordings of an infrared tracker cannot simply be applied to webcam gaze. `train-live`
therefore converts the dataset to 30 Hz, adds simulated noise, smooths it, cuts it into 8 s windows, and scores
each model with one participant held out at a time.

MCC over the 17 participants, 95% bootstrap interval. The noise is given as a fraction of the screen width:

| Noise | Kalman | B-spline | B-spline adaptive | Kosch |
|---|---|---|---|---|
| 0% | 0.22 [0.11, 0.31] | 0.15 [0.07, 0.25] | 0.23 [0.14, 0.33] | 0.00 |
| 1% | 0.25 [0.16, 0.33] | 0.22 [0.15, 0.31] | 0.19 [0.13, 0.27] | 0.00 |
| 2% | 0.25 [0.16, 0.33] | 0.16 [0.11, 0.21] | 0.16 [0.10, 0.23] | 0.00 |
| 3% | 0.23 [0.15, 0.31] | 0.07 [0.01, 0.14] | 0.11 [0.03, 0.17] | 0.00 |
| 4% | 0.21 [0.13, 0.29] | 0.04 [-0.01, 0.09] | -0.02 [-0.07, 0.03] | 0.00 |
| 5% | 0.19 [0.11, 0.26] | 0.04 [-0.01, 0.08] | 0.10 [0.04, 0.16] | 0.00 |

A model is used if its interval stays above zero at the measured noise *and* at all lower levels.

- **Kalman** is the main model, usable at all levels. It is still weak: at 2% noise it recognizes 44% of the high
  workload windows and calls 18% of the low ones high. **Green therefore does not mean that workload is low.**
- **B-spline models** are usable up to 3% noise. They recognize only 13% to 29% of the high workload windows.
  The adaptive model's score at 5% is not trusted, because it fails at 4%.
- **Kosch is not usable.** It answers "high" for every window at every level. The application reports that
  instead of a prediction. It would also need the target position, which the other models do not.
- **Fast targets are not supported.** The dataset has no fast trials with low workload, so nothing can be learned
  about them. All models then answer "uncertain".

For comparison, whole slow trials at 250 Hz give 0.30 (Kalman), 0.10 (B-spline), 0.16 (adaptive) and 0.07 (Kosch).

**Noise must match.** Gaze that is noisier than the training data looks like a high workload. A Kalman model
trained at 5% and tested at 6.25% calls 96% of the low workload windows high. For this reason the levels are
close together, and noise more than 10% above the highest level is refused.

## First recording with a person

One person, one circular trial, built-in camera of a MacBook Air M1, gaze calculation of `gazetimation`:

| Measurement | Result |
|---|---|
| Frames | 30.0 per second, none dropped, eyes found in all of them |
| Calibration error | 58 mm (6 degrees) |
| Gaze to target | 85 mm, median |
| Correlation with the target | Horizontal 0.78 (mirrored axis), vertical -0.09 |

The gaze was unusable. Vertical movements were not measured at all, and three points in the same column gave very
different values. Within a point the gaze drifted slowly, which fits a turning head better than moving eyes. The head
pose was not recorded, so this is a likely cause and not a proven one. The application still showed workload
estimates, because it only checked the noise. They were meaningless.

Two changes followed: the limit for the calibration error and the head compensation. In a simulation with known gaze,
a landmark error of 0.3 pixels and an eye as assumed, the error on the validation points changed like this:

| Head | `gazetimation` | Head-compensated |
|---|---|---|
| Still | 5 mm | 4 mm |
| Turned by 5 degrees after calibration | 17 mm | 3 mm |
| 40 mm closer after calibration | 25 mm | 3 mm |
| Random turns up to 4 degrees at each point | 11 mm | 3 mm |

If the real eye differs from the assumed one, up to 14 mm remain after a turn of 5 degrees, and in one of three
cases the old calculation was slightly better. **Whether it helps a real person is open until the next recording.**

## Performance

MacBook Air M1, 8 GB, macOS 27, Python 3.13, no GPU. **The camera was replaced by a still, public-domain portrait
delivered at 30 frames per second.** Face detection, threads, window, models and recording were real. The
gaze numbers were simulated, since a still portrait cannot follow a target.

| Measurement | Result |
|---|---|
| Processed frames | 30.0 per second, 0 of about 600 dropped |
| Displayed images | 54 per second, 95% of the intervals below 19 ms |
| Frame to gaze | 9.6 ms median, 10.8 ms for 95% |
| One model decision | 0.8 ms median, 1.9 ms for 95% |
| Frame to prediction | 31 ms median, 39 ms for 95% |
| Processor | 112% of one core, of eight |
| Memory, peak | 358 MB |

- **Bottleneck:** none below 30 frames per second in this test. Showing the image takes most of the time in the
  main thread, 18 ms per image, and keeps the display slightly below 60 Hz. Opening the window took 0.3 s once.
- **A decision describes the past.** It covers the last 8 s, and the majority of five votes needs about 3 s more to
  change. This delay is far longer than the computing time.
- **With the real camera** the figures were the same: 30.0 frames per second, 58 images per second, 30 ms from
  frame to prediction, 113% of one core, 359 MB.
- **Not measured:** the camera's own delay, long sessions.

## Deviations from the paper

| Part | Paper | Here | Reason |
|---|---|---|---|
| Gaze library | `gazetimation` | Its calculation, ported ([licence](../licenses/gazetimation.txt)) | Version 0.2.3 does not run with current MediaPipe and NumPy |
| Face landmarks | MediaPipe Face Mesh, through the library | MediaPipe Face Landmarker, same 478 points | Face Mesh was removed from MediaPipe |
| Head pose fit | RANSAC, 3 mm tolerance | Least squares | RANSAC found no solution for the test portrait. `webcam.pose_fit: library` restores it |
| Gaze calculation | `gazetimation` | Own calculation with head pose | The result of `gazetimation` also changes with the head. `webcam.gaze_model: gazetimation` restores it, as an arrow from the pupil |
| Calibration | Not described | 9 points plus 4 for validation | Camera pixels say nothing about the screen |
| Smoothing | "Temporal smoothing" | Mean of 8 frames | Default of `gazetimation` |
| Window, step, votes | Not stated | 8 s, 1 s, 5 | Assumptions |
| Main model | Text suggests adaptive B-spline | Kalman | Best result under webcam conditions. The others run too |
| Training for the webcam | Not described | 30 Hz, simulated noise, slow trials | See above |
| Kalman scaling | Range of the target | Screen size | Works without knowing the target |
| B-spline thresholds | Published values | Fitted in training | The published values belong to 250 Hz data |

With the library's own fit, the port returns the same numbers as the original code (the reference values are in
`tests/gazetimation_reference.json`).

## Limitations

- **Webcam gaze is not equivalent to the 250 Hz eye tracker.** In a simulation, a landmark error of 0.3 pixels
  moved the gaze by about 15 mm on the screen.
- **The scores come from simulated noise.** Real noise is not independent from frame to frame and changes with
  light, glasses and posture. The scores estimate how the models might do with a webcam. They are not a
  measurement.
- Noise is measured while looking at fixed points, before the trial. If it grows later, the result drifts
  towards "high".
- The correction for head movements assumes an average eye. Keeping the head still remains important.
- `confidence` is how far the eyes are open, from 0 to 1, because neither MediaPipe nor `gazetimation` reports a
  confidence per frame. It is not a probability.
- Without a secondary task, a session has no true workload label. Nothing here can check a prediction then.
- The dataset has only 17 participants, and the cues found in [Phase 2A](results.md#what-the-models-may-really-measure)
  apply to it. The live models use the controlled variant and slow trials, which avoid the two known ones.
- Newer MediaPipe versions send usage statistics to Google. `requirements.txt` pins 0.10.33, which does not.
- This is experimental research software, not a medical or safety device.
