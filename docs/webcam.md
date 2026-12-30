# Phase 2B: webcam application

The application shows a moving target, estimates where the user looks from webcam images, and runs the models
of Phase 2A on the result about once per second. It follows the paper's description: `gazetimation` on a
laptop webcam at 30 Hz, temporal smoothing, classification on sliding windows, a majority vote, and a green,
red or gray indicator.

**It runs with a real camera, and in the last of three [sessions with a person](#sessions-with-a-person) the gaze
followed the target**, well horizontally and weakly vertically. Whether the workload estimate is right is unknown,
because no session has a true label yet. The defaults follow the paper where it says what it did, even where an
alternative worked better. Every number below says how it was obtained.

- [Run it](#run-it)
- [How it works](#how-it-works)
- [Which models can be used](#which-models-can-be-used)
- [Sessions with a person](#sessions-with-a-person)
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
| `--hide-feedback` | Shows only the target, and a warning if the head moves. Use it for data collection, because feedback distracts |
| `--simulate` | Invented gaze instead of the camera, to try the software |

Keys: space continues, `R` repeats the calibration, Escape or `Q` quits.

### Gaze check

How well does the gaze follow a target while there is nothing else to do? The check takes about three minutes and needs
neither the dataset nor `train-live`:

```bash
python3.13 -m src.main gaze-quality
```

1. Calibrate as usual, with the head resting against something if possible. The result also lists the errors of the
   other gaze calculations. If the chosen one stays above 3 degrees, repeat with `R`, at most twice, then continue.
2. Follow the target in three slow trials of 26 s: a circle, a rectangle and a wave. Each starts with the point in the
   middle.
3. Look at four more points, which follow the last trial at once.

All four gaze calculations are then compared on this recording, with and without the
[correction before each trial](#how-it-works):

| Column | Meaning |
|---|---|
| Error after calibration | Distance between the gaze and four points that the calibration did not use |
| Error after trials | The same after the last trial, with the correction from before it |
| Distance to target | Median during a trial. Contains the delay of the eyes |
| Followed share | How far the gaze moves when the target moves, sideways and vertically. 100% is the whole way. Neither a constant shift, nor noise, nor the delay of the eyes changes it |

Gaze with the head out of place is left out. A calculation is good enough if it follows at least 70% of the vertical
movement with at most 3 degrees of error after the trials, in six trials on two different days. This was
[fixed before the first recording](phase_2c_plan.md#3-steadier-vertical-gaze-built-not-yet-recorded).
`gaze-quality --session recordings/<first> recordings/<second>` evaluates several recordings together.

### Speech check

`gazetimation` finds the head position from six points of the face, three of which are the chin and the corners of the
mouth. Speaking alone may therefore move the gaze point. This matters, because in the dataset only high workload trials
contained speaking. The check measures it in about five minutes and needs neither the dataset nor `train-live`:

```bash
python3.13 -m src.main speech-check
```

1. Calibrate as for the [gaze check](#gaze-check).
2. Look at the middle of the screen in six parts of 34 s. A digit appears there and changes every 2 s.
3. The parts change between silent and speaking. When speaking, say each digit aloud, in your own language.

The eyes stay at the same place, so a gaze point that moves with the mouth is wrong. The result is the typical shift per
spoken digit for all four gaze calculations, without the movement that also happens in silence. Up to 10% of the
screen height is accepted ([how it is measured, and why 10%](phase_2c_plan.md#2-speech-check-recorded-once-no-verdict-yet)).
No sound is recorded. `speech-check --session recordings/<session>` evaluates a recording again.

`python3.13 -m src.main replay recordings/<session>` runs a recording through the models again and compares
all decisions. `python3.13 -m src.main performance recordings/<session>` prints its figures.

**Privacy.** Images stay in memory and are never sent anywhere. A session stores numbers, not images, in `recordings/`,
which git ignores: the gaze, the head position, eight points of the face and the opening of the mouth. Raw video is only
recorded with `webcam.record_video: true`, and sound never.

## How it works

```mermaid
flowchart LR
  subgraph camera [Camera thread, 30 Hz]
    CAM[OpenCV frame<br/>+ timestamp] --> FACE[Face landmarks<br/>and head pose] --> ARROW[Gaze point<br/>camera pixels]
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
| Camera image | Pixels of the image | Face landmarks, gaze point of `gazetimation` |
| Camera plane | Approximate millimetres from the camera | Only with `gaze_model: head_compensated`, before calibration |
| Normalized | Fraction of the screen, (0, 0) top left, (1, 1) bottom right | Everything after calibration |
| Screen | Points of the display | Drawing only |
| Dataset screen | 1680 x 1050 pixels | Input of the models, as in training |

**Gaze.** The gaze point of `gazetimation` is used, as in the paper. It lies in the camera image and moves with the
head, so **the head has to stay where it was during calibration** (see below). Three alternatives can be chosen with
`webcam.gaze_model`. They are additions of this project and not part of the paper:

| `webcam.gaze_model` | Calculation | Made for |
|---|---|---|
| `gazetimation` (default) | As in the paper | |
| `gazetimation_fixed_mouth` | The same, but the chin and the corners of the mouth are held still on the face | Speaking |
| `gazetimation_arrow` | The point of `gazetimation` relative to the pupil | Head movements |
| `head_compensated` | Finds the center of the eyeball from the head pose, and follows the line through the iris to the plane of the screen | Head movements |

For `gazetimation_fixed_mouth`, the application learns during the calibration where the chin and the corners of the
mouth lie on the face of this person, as the median over all frames. Afterwards it puts them there in every frame. They
then move only with MediaPipe's head pose, which rests on points of the eyes, the nose and the cheeks, and on none of
the lips or the chin. While the mouth is closed, the result stays close to that of `gazetimation`.

**Head position.** The paper describes no control of the head, so this is an addition. It does not change how gaze or
workload are computed, it only decides which gaze is used.

1. Before the calibration, a dashed outline of a head is drawn over the mirrored camera image. A thin outline shows
   where the head is, and a short text says how to move. The calibration only starts once the head is in place.
2. The median head position during the calibration becomes the reference. If the head left it for more than 20% of the
   time, the calibration has to be repeated.
3. Before each trial, and with `--reuse-calibration`, the head has to be back at the reference: within 10 mm to the
   side, up or down, 30 mm nearer or farther, and 5 degrees of rotation (`calibration.head_return_limits`).
4. The head position at the point shown right before the trial becomes the reference for this trial, because the gaze
   is corrected there (see below).
5. During the trial, gaze recorded with the head more than 5 mm to the side, up or down, 20 mm nearer or farther, or
   turned by more than 3 degrees counts as lost (`calibration.head_limits`, also used within a calibration). After half
   a second the indicator turns gray, and the outline and the way back are shown. Estimates return when the 8 s window
   is free of the movement.

**Why 5 mm?** Until the first speech check the limit was 10 mm, which is far too wide for `gazetimation`. With the
calibrations of three recordings, 10 mm to the side move its gaze point by about 50 mm on the screen, and 10 mm up or
down by 90 to 145 mm. Distance and rotation matter much less. The four parts of the speech check show what a person
without a support for the head can hold. The first 2 s of each part served as the reference:

| Largest movement: shift, distance, rotation | Time in place, by part | Shift of `gazetimation` while in place, median |
|---|---|---|
| 10 mm, 30 mm, 5 degrees | 100%, 100%, 100%, 100% | 37 mm |
| **5 mm, 20 mm, 3 degrees** | 100%, 92%, 77%, 100% | 34 mm |
| 4 mm, 15 mm, 2 degrees | 92%, 53%, 52%, 90% | 27 mm |
| 3 mm, 10 mm, 2 degrees | 54%, 43%, 14%, 90% | 23 mm |

Only 3 to 4 mm would keep the usual shift below 3 degrees (29 mm), but then a trial would often have no estimate at
all, because 80% of each window must be usable. 5 mm is a compromise that stops large movements. It does not make the
gaze accurate. **Resting the head against something should help more than any limit**, as long as the chin stays free for
speaking. This has not been measured yet. Millimetres are approximate, because the field of view of the camera is
assumed.

**Calibration.** The user looks at 9 points. An affine or quadratic mapping is chosen by leaving out one point
at a time. The point in the middle is then shown again for the correction described below. Four *other* points
measure the error, in millimetres and degrees, and the noise. The result
is shown with the models it permits, and can be accepted or repeated. Above an error of 3 degrees (29 mm) no
workload is estimated. The limit is an assumption: a wrong but *constant* mapping hardly affects the Kalman model
(MCC 0.19 to 0.24 for errors up to 60 mm in a simulation), but a large error is a sign that the gaze depends on
something else than the eyes.

**Correction before each trial.** A head never stays exactly where it was, and 1 mm moves the point of `gazetimation` by
about 1 cm on the screen. Right before each trial, the user therefore looks for 2 s at a point in the middle, which is
also the first point of the calibration. The whole mapping is moved until the gaze lies where it lay during the
calibration. Eye trackers have a similar procedure and call it drift correction. The paper does not mention one, so this
is an addition of this project.

It removes a shift that is the same everywhere on the screen, and nothing else. A gaze that follows only a part of a
movement still does, and if the head has not moved, nothing changes. It was tried on the recording of the
[first speech check](#first-speech-check), which was made before and contains three calibrations. Each of them was used
for the points of the other two, first as it was, then corrected with the middle point shown there. The person had moved
in between, so this is harder than a normal session. Error at the other 12 points, mean of the six combinations:

| Calculation | Without the correction | With it |
|---|---|---|
| `gazetimation` | 8.6 degrees | 4.4 degrees |
| `gazetimation_fixed_mouth` | 10.4 degrees | 6.0 degrees |
| `gazetimation_arrow` | 18.9 degrees | 12.2 degrees |
| `head_compensated` | 9.3 degrees | 3.6 degrees |

**It does not last.** The head keeps moving during a trial. In the four parts of that recording, each about as long as a
trial, the person looked at the middle all the time. The gaze of `gazetimation` was 73 to 90 mm away from it without the
correction (median of each part), and 19 to 72 mm with it.

**Time.** Camera, display and models share one monotonic clock. The target position is stored for every drawn
image and interpolated at the time of each gaze sample. It is never extrapolated, and unknown if the display
stood still for more than 0.1 s.

**Windows.** 8 s long, moved by 1 s. Blinks are interpolated. The indicator turns gray if the camera or the
eyes are lost for more than 0.5 s, if the head moved, if fewer than 80% of a window are valid, if the features lie
outside the range of the training data, or if the votes are tied.

**Recording.** Each session has a folder with `session.json` (settings, calibration, models), `samples.csv`,
`stimulus.csv`, `trials.csv` and `predictions.csv`. Each sample also holds the head pose, the position of the iris,
the arrow of `gazetimation`, the eight face points it is computed from and the opening of the mouth, so other gaze
calculations can be tried later on the same recording. A replay gave the same decisions and scores, for all 196
decisions of a simulated session and all 68 of the third session with a person. Recordings made before the face points
were added stay readable.

## Which models can be used

A model trained on 250 Hz recordings of an infrared tracker cannot simply be applied to webcam gaze. `train-live`
therefore converts the dataset to 30 Hz, adds simulated noise, smooths it, cuts it into 8 s windows, and scores
each model with one participant held out at a time.

MCC over the 17 participants, 95% bootstrap interval. The noise is given as a fraction of the screen width:

| Noise | Kalman | B-spline | B-spline adaptive | Kosch |
|---|---|---|---|---|
| 0% | 0.27 [0.18, 0.36] | 0.00 | 0.00 | 0.00 |
| 1% | 0.26 [0.15, 0.36] | 0.00 | 0.00 | 0.00 |
| 2% | 0.23 [0.14, 0.32] | 0.00 | 0.01 [0.00, 0.02] | 0.00 |
| 3% | 0.20 [0.12, 0.28] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] | 0.00 |
| 4% | 0.18 [0.11, 0.23] | 0.01 [0.00, 0.02] | 0.01 [0.00, 0.02] | 0.00 |
| 5% | 0.12 [0.08, 0.16] | 0.03 [0.02, 0.06] | 0.01 [0.00, 0.03] | 0.00 |

A model is used if its interval stays above zero at the measured noise *and* at all lower levels.

- **Kalman** is the main model, usable at all levels. It is still weak: at 2% noise it recognizes 51% of the high
  workload windows and calls 25% of the low ones high. **Green therefore does not mean that workload is low.**
- **B-spline models are not usable with the published thresholds.** They answer "low" for almost every window. This
  includes the adaptive model, which the paper's text suggests for the application. Thresholds fitted in training
  (`bspline.threshold_source: training` in `realtime.model_settings`) gave MCC 0.07 to 0.23 up to 3% noise.
- **Kosch is not usable.** It answers "high" for every window at every level. The application reports that
  instead of a prediction. It needs the target position too.
- **Fast targets are not supported.** The dataset has no fast trials with low workload, so nothing can be learned
  about them. All models then answer "uncertain".

For comparison, whole slow trials at 250 Hz give 0.30 (Kalman), 0.10 (B-spline), 0.16 (adaptive) and 0.07 (Kosch).

**Noise must match.** Gaze that is noisier than the training data looks like a high workload. A Kalman model
trained at 5% calls 34% of the low workload windows high at 5% noise, and 50% at 6.25%. For this reason the levels are
close together, and noise more than 10% above the highest level is refused.

## Sessions with a person

One person, three sessions with one circular trial each, built-in camera of a MacBook Air M1.

**First session**, with `gazetimation_arrow`:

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
cases the old calculation was slightly better.

**Second session**, with `head_compensated`. The three calculations were compared afterwards on the same recording:

| Calculation | Calibration error | Gaze to target, median |
|---|---|---|
| `gazetimation` (default, as in the paper) | 21 mm | 193 mm |
| `gazetimation_arrow` | 27 mm | 83 mm |
| `head_compensated` | 20 mm | 77 mm |

The point of `gazetimation` was reconstructed from the recorded values. After calibration the head came about 7 cm
closer to the screen, and later moved back and forth. **None of the three is accurate enough**, and the default
suffers most from such movements. The calibration error does not show this, because the head was still at that time.
The workload estimates of this session, "high" in all 17 windows of the Kalman model, are therefore meaningless. The
application now checks the head position, which it did not do then.

**Third session**, with `gazetimation` and the outline for the head:

| Measurement | Result |
|---|---|
| Head in place | 100% of the trial |
| Calibration error | 16 mm (1.7 degrees) |
| Gaze to target | 47 mm, median (20 mm horizontally, 37 mm vertically) |
| Share of the target's movement that the gaze follows | 87% horizontally, 29% vertically |

**This is the first session that is clearly better than not following the target at all.** Someone who only looks at
the middle of the circle would be 85 mm away from it. In the second session the same calculation gave 193 mm.

**The vertical direction is weak.** The head moved up and down by about 8 mm, which is within the limits. In the
camera image, this moves the point of `gazetimation` more than the eyes do (standard deviation 5.2 against 3.3
pixels). The two alternatives that existed then depend less on the head position and follow more of the vertical
movement:

| Calculation | Calibration error | Gaze to target, median | Followed horizontally | Followed vertically |
|---|---|---|---|---|
| `gazetimation` (default, as in the paper) | 16 mm | 47 mm | 87% | 29% |
| `gazetimation_arrow` | 30 mm, above the limit | 43 mm | 91% | 72% |
| `head_compensated` | 15 mm | 40 mm | 85% | 53% |

**The workload estimate was "low" in all 17 windows, which proves little:**

- No secondary task was stated, so there is no true label to compare with.
- Vertical movements that are measured too small push the Kalman model towards "low". The same reduction, applied to
  the dataset with 1% noise and held-out people, lowers the share of high workload windows it recognizes from 49% to
  25%. Of the 51 circular trials with high workload, 35% then look like this session, with "low" in every window. Of
  the 17 with low workload, 88% do.
- The answer is not robust. Enlarging the vertical direction to its full size afterwards also enlarges its noise. With
  the model for that noise, 8 of the 17 windows become "high".

The shares are slopes over the whole trial. The [gaze check](#gaze-check) leaves out the first 2 s and removes the delay
of the eyes. Measured like this, `gazetimation` follows 91% horizontally and 34% vertically, `gazetimation_arrow` 91%
and 81%, `head_compensated` 89% and 55%.

`gazetimation` is still the default, because this project reproduces the paper. The paper reports no webcam
accuracy, so its result cannot be compared with these numbers.

### First speech check

One person looked at digits in the middle of the screen, 28 in silence and 28 while saying them aloud. The lips moved
with 25 of the spoken digits and with none of the silent ones, so the recording counts. The result, by the
[rules](phase_2c_plan.md#2-speech-check-recorded-once-no-verdict-yet) fixed before it was made:

| Calculation | Calibration error | Shift per spoken digit [95% interval] | Verdict, with a limit of 18 mm |
|---|---|---|---|
| `gazetimation` (default, as in the paper) | 5.7 degrees | 115 mm [53, 161] | None, the calibration error is above 3 degrees |
| `gazetimation_arrow` | 3.0 degrees | 1266 mm [255, 2010] | None, only 16 digits could be measured |
| `head_compensated` | 1.9 degrees | 17 mm [0, 26] | None, only 16 digits could be measured |

**No calculation passes, and none formally fails.** The recording still shows four things.

**Speaking moves the gaze point of the default calculation.** All 16 digits moved it by at least 14 mm, and four of them
by 13 to 27 cm. The median is 36 mm, against 7 mm in silence. The poor calibration is not the reason: with three other
calibrations, one of them accurate to 1.7 degrees, the shift is 82 to 119 mm, and every interval starts at 39 mm or
more.

**The mouth is the cause.** `gazetimation_fixed_mouth` holds the chin and the corners of the mouth where they lay during
the calibration. The rest of the calculation is the same, and on the same recording it gives 12 mm [0, 20]. It was added
after this recording and has the same calibration problem (6.9 degrees), so this is no verdict either.

**The default calculation hardly tolerates head movements.** The calibration failed three times, with 4.9 to 5.7
degrees. Between its points and the check of its error, the head sank by 2 to 3 mm. This explains about three quarters
of the vertical error, because 1 mm shifts the gaze point by about 1 cm on the screen: the whole calibrated height
covers only 25 to 39 pixels of the camera image. The outline for the head allows 10 mm, which is far too much here.

**The vertical direction of `head_compensated` is not reliable either.** While speaking, the person held the head 3 to 4
degrees higher, and the gaze point lay about 6 cm higher all the time. The table does not contain this, because the
check removes slow changes.

Blinks hid 9 of the 25 spoken digits. The person blinked about 25 times per minute while speaking and 4 to 10 times in
silence. Since then, the check has 48 digits per condition instead of 28.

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
- **With the real camera** the figures were similar. Third session with a person: 30.0 frames per second, none dropped,
  56 images per second, 32 ms from frame to prediction, 114% of one core, 326 MB.
- **Not measured:** the camera's own delay, long sessions.

## Deviations from the paper

| Part | Paper | Here | Reason |
|---|---|---|---|
| Gaze library | `gazetimation` | Its calculation, ported ([licence](../licenses/gazetimation.txt)) | Version 0.2.3 does not run with current MediaPipe and NumPy |
| Face landmarks | MediaPipe Face Mesh, through the library | MediaPipe Face Landmarker, same 478 points | Face Mesh was removed from MediaPipe |
| Head pose fit | RANSAC, 3 mm tolerance | Least squares | RANSAC found no solution in any of 135 frames of the test portrait. `webcam.pose_fit: library` restores it |
| Calibration | Not described | 9 points plus 4 for validation | Camera pixels say nothing about the screen |
| Head position | Not described | Outline to fill, gray indicator after a movement | The calibration only holds for one head position |
| Correction | Not described | One point before each trial | Even small head movements shift the gaze |
| Smoothing | "Temporal smoothing" | Mean of 8 frames | Default of `gazetimation` |
| Window, step, votes | Not stated | 8 s, 1 s, 5 | Assumptions |
| Main model | Text suggests adaptive B-spline | Kalman | The only usable one under webcam conditions. The others run too |
| Training for the webcam | Not described | 30 Hz, simulated noise, slow trials | See above |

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
- **Head movements after calibration shift the gaze**, even those too small for the warning.
- **Vertical gaze is weak.** In the best session with a person, the default calculation followed only 29% of the
  vertical movement. This pushes the estimate towards "low".
- **Speaking moves the gaze point** of the default calculation, typically by several centimetres
  ([first speech check](#first-speech-check)). While a person speaks, "high" may mean nothing else.
- The Kalman model scales gaze with the range of the target, as in the paper. It needs to know the target.
- `confidence` is how far the eyes are open, from 0 to 1, because neither MediaPipe nor `gazetimation` reports a
  confidence per frame. It is not a probability.
- Without a secondary task, a session has no true workload label. Nothing here can check a prediction then.
- The dataset has only 17 participants, and the cues found in [Phase 2A](results.md#what-the-models-may-really-measure)
  apply to it. The live models use the controlled variant and slow trials, which avoid two of them. The other two
  remain: in the dataset, low workload trials were always silent and always came first.
- Newer MediaPipe versions send usage statistics to Google. `requirements.txt` pins 0.10.33, which does not.
- This is experimental research software, not a medical or safety device.
