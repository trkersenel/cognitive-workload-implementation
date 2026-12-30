# Phase 2C plan: do the estimates measure workload?

**Status: steps 1 and 2 of 10 are done. Step 3 needs a recording on a second day.** The paper's gaze calculation fails
the speech check: when a person speaks, its gaze point leaves the screen. `head_compensated`, an addition of this
project, passes. Answers can therefore be spoken, and the main tests use `head_compensated`, with the paper's
calculation next to it. In the first gaze check, it was also the only one that reached the goal.

The webcam application of Phase 2B runs, and its gaze follows the target when the head stays in place. Whether its
workload estimates are right is unknown. Phase 2C answers that with an experiment on people the models have never seen.

The paper reports no accuracy for its webcam application. This phase therefore **extends** the paper instead of
reproducing it. The paper's method is part of every comparison, and each change made by this project is reported next
to it under its own name.

- [In short](#in-short)
- [What exists and what is missing](#what-exists-and-what-is-missing)
- [Why the original design cannot be copied](#why-the-original-design-cannot-be-copied)
- [The experiment](#the-experiment)
- [Paper or own addition](#paper-or-own-addition)
- [Steps](#steps)
- [Risks](#risks)
- [To decide](#to-decide)
- [Where the numbers come from](#where-the-numbers-come-from)

## In short

1. In the study behind the dataset, people spoke aloud in every high workload trial and were silent in every low one.
   The paper's webcam calculation uses the chin and the mouth, so speaking alone could look like workload.
2. The experiment therefore has three conditions: no task, repeating digits at once (speaking without memory load), and
   a 3-back memory task. Workload is only claimed if the model separates the last two as well.
3. It needs 15 test people with one session of about 30 minutes each. Fewer people allow weaker claims.
4. A check of five minutes showed that the paper's gaze calculation does not survive speaking, and that one alternative
   does. The main tests therefore use the alternative, and the paper's calculation is reported next to it.
5. All settings are frozen and published before the first test person.

## What exists and what is missing

| Needed for the experiment | State | Where |
|---|---|---|
| Camera, gaze, calibration, outline for the head | Exists | `src/eye_tracking/`, `src/app.py` |
| Target on the paths of the dataset, matched to the gaze in time | Exists | `src/stimulus.py`, `src/synchronization.py` |
| Live decisions, majority vote, gray state | Exists | `src/realtime.py` |
| Screen without indicator and gaze, for participants | Partly. A warning still appears when the head moves | `realtime --hide-feedback` |
| Recording and exact replay | Exists, with one calibration per recording and a correction before each trial | `src/recording.py` |
| MCC, balanced accuracy, precision, recall, scores per person | Exists | `src/evaluation/metrics.py`, `experiments.py` |
| All four models at 30 Hz, tested on held-out people | Exists for the dataset | `src/evaluation/live_models.py` |
| Labelled webcam trials in the format of the offline experiments | Exists, but no command uses it | `to_trials` in `src/recording.py` |
| Workload label | Partly. `--n-back` gives all trials of a run the same label, and 0 means "no task", so repeating digits has no label of its own | `src/app.py`, `src/recording.py` |
| Comparison of gaze calculations on one recording | Exists | `gaze-quality`, `src/study/gaze_quality.py` |
| Digits by ear, expected answers, score | Missing | |
| Random order, several blocks, breaks, rating of the effort | Missing | |
| Participant code and role (development, pilot or test) | Missing | |
| Check of the gaze after a block | Exists for the gaze check, not yet for the blocks of the experiment | `src/app.py` |
| Evaluation over several people with frozen settings | Missing | |
| Protocol and consent form | Missing | |

## Why the original design cannot be copied

### Low workload was silent

Kosch et al. let participants say the digits aloud in all n-back trials. In the low workload trials they had no task
at all. The paper adopts these labels. Whether speaking influenced the infrared tracker is unknown. For the webcam it is
a direct problem: `gazetimation` finds the head position from six points of the face, and three of them are the chin
and the corners of the mouth.

In a simulation with an average face, eyes and head perfectly still, a chin 4 to 8 mm lower moved the gaze point by 6 to
12 cm on the screen. The next table shows what shifts of different sizes do to the Kalman model, if each spoken digit
causes one for 0.4 s. The last two columns are balanced accuracies, where 0.5 is chance.

| Shift with each spoken digit | Low workload trials called high | Silent low against speaking 3-back | Speaking low against speaking 3-back |
|---|---|---|---|
| None | 25% | 0.71 | 0.71 |
| 5% of the screen height, 9 mm | 25% | 0.72 | 0.72 |
| 10%, 18 mm | 28% | 0.73 | 0.71 |
| 15%, 27 mm | 39% | 0.75 | 0.68 |
| 20%, 36 mm | 50% | 0.77 | 0.64 |
| 40%, 72 mm | 91% | 0.87 | 0.53 |

**The artifact would look like a success.** With a large shift, the comparison used by the paper reaches 0.87, although
the model hardly detects workload any more (0.53). Slower movements do less harm: if each shift lasts 0.8 s, low
workload is called high in 26% of the trials at 20% of the screen height, and in 50% at 40%.

**Two recordings confirm the problem.** With `gazetimation`, each spoken digit moved the gaze point by 128 mm (root mean
square), and after the first ones it was hardly ever on the screen. [Details](webcam.md#result-of-the-speech-check)

### Low workload always came first

In all 51 sessions of the dataset (17 people, three shapes), the trial without a task was recorded first, as Kosch et
al. describe. Low workload is therefore also the first contact with a target. Among the slow n-back trials, the
position had no visible influence on the decisions. The first position cannot be checked, because only one condition
ever had it. [Details](results.md#speaking-and-the-first-trial)

### What speaks for the method

People spoke at all three n-back levels, and still the Kalman model calls more trials high when the task gets harder:

| No task | 1-back | 2-back | 3-back |
|---|---|---|---|
| 25% | 43% | 53% | 67% |

3-back lies 24 percentage points above 1-back (95% interval 12 to 36). This holds for the short windows of the webcam
application. With whole trials, as in the paper, the rise is 10 points (-6 to 26) with one model per condition and 18
(4 to 31) with one model for all trials. The step from no task to 1-back, where speaking starts, is of similar size or
larger. The dataset suggests that the model reacts to more than speaking, but does not prove it.
[Details](results.md#speaking-and-the-first-trial)

## The experiment

### Conditions

| Condition | Besides following the target, the person | Label | Purpose |
|---|---|---|---|
| `none` | does nothing | Low | The low workload of the paper |
| `repeat` | hears digits and says each one at once | Low, with speaking | Separates speaking from workload |
| `3-back` | says the digit heard three digits earlier | High | The high workload of the paper, at its hardest level |

Each trial has ten digits, as in Kosch et al. One every 2.5 s follows from the length of their trials. `repeat` needs
ten spoken answers and `3-back` seven, so the control contains more speaking than the task. Only 3-back is used, because
it gives the clearest difference. The result will not cover easier tasks.

### One session

1. Consent, instructions, and one practice trial per condition.
2. Three blocks. Each has a calibration, six trials, and a check of the gaze at four points.
3. Each trial: look at a point in the middle (2 s), follow the target (26 s), rate the mental effort from 1 to 9, rest.

This makes 18 trials: each condition twice with each of the three shapes, always at the slow speed, because the dataset
has no fast trials with a low workload to learn from. The order is random, within three rules:

- Each condition opens one of the three blocks.
- Each block contains each condition twice and each shape twice.
- The same condition never comes twice in a row.

During a trial, participants see only the target. The experimenter does not see the predictions either, and notes on a
sheet made before the session which answers were given and which were right. Neither sound nor video is recorded.

### What is measured

| Question | Measure |
|---|---|
| Is the gaze right? | Error at the four points before and after each block. Share of the target's movement that the gaze follows, in trials without a task |
| Did the task create workload? | Rating after each trial, share of right answers |
| Is the workload estimate right? | One decision per trial, compared with the condition |

The first and the last question are evaluated and reported separately. The decision of a trial is the majority of the
Kalman decisions made in it. If fewer than half of the windows got a decision, the trial counts as half right, which is
what guessing would give. Withholding difficult trials therefore brings no advantage.

### Main tests

The Kalman model is trained on the dataset only, never on a study participant. Balanced accuracy is computed for each
person and averaged over people. A test succeeds if the 95% interval of that average (t distribution over people) lies
above 0.5.

1. `none` against `3-back`, the comparison of the paper.
2. `repeat` against `3-back`. It only counts if the first test succeeds, which keeps the risk of a false success as low
   as with a single test.

| Test 1 | Test 2 | Conclusion |
|---|---|---|
| Succeeds | Succeeds | The method detects memory load through a webcam, in people it has never seen |
| Succeeds | Fails | It may only react to speaking, or the study was too small to tell |
| Fails | | The effect seen in the dataset does not carry over to the webcam, or is much smaller there |

Balanced accuracy leads because MCC is undefined for a person whose trials all get the same answer. MCC, precision,
recall and F1 are reported next to it.

**Which gaze calculation the main tests use** was settled by the speech check in step 2. The rule, fixed before: the
paper's `gazetimation` if it passes, otherwise the best calculation that passes. `gazetimation` failed, so the main
tests use `head_compensated`, and the results of `gazetimation` are reported next to it. All calculations run on the
same recordings, so nobody has to take part twice.

Additional results, marked as such:

- Kosch and both B-spline models, with the published thresholds and with thresholds fitted on the dataset. **A ranking
  is not possible.** In the simulation, both B-spline models call every trial low with the published thresholds, and
  Kosch calls every trial high. With fitted thresholds, it would take about 30 to 40 people for an 80% chance to show
  that Kalman is better.
- The decisions per second, as the application shows them, and the share of withheld answers per condition.
- Three rules that never look at the eyes: head movement only, lost samples only, always the same answer. In Phase 2A,
  such a rule scored as well as the published models.

### How many people

Chance that a test succeeds, with six trials per condition and person, if the webcam works as well as in the simulation.
The right half assumes that the effect is only half as large.

| Test people | Test 1 | Test 2* | Test 1, half the effect | Test 2*, half the effect |
|---|---|---|---|---|
| 5 | 45% | 21% | 28% | 10% |
| 10 | 88% | 58% | 60% | 27% |
| **15** | **98%** | **80%** | **80%** | **41%** |
| 20 | > 99% | 92% | 90% | 54% |

\* The dataset has no `repeat` condition. 1-back stands in for it: it also needs speaking but is harder, so the real
difference should be larger.

15 people is the target and 20 is better. With five, the result is a description and not a test. One person can only
show that the software works.

### Who is counted

- **Development:** the person whose recordings were used to choose the settings. Never part of the test.
- **Pilot:** two or three people who try the whole session. Never part of the test either.
- **Test:** adults who have not used the application before.

Rules for leaving something out, fixed now:

- A block does not count if three calibrations in a row stay above the limit of 3 degrees.
- A trial is repeated at the end of its block if something outside interrupted it. The experimenter decides this without
  knowing the prediction.
- A person does not count with fewer than two valid blocks, or if they gave fewer than half of the 3-back answers,
  right or wrong.
- **Nothing is left out because of a prediction or a poor gaze during a trial.** Weak pursuit can come from the workload
  itself. In the dataset, dropping windows whose gaze follows less than half of the vertical movement would remove 3.7%
  of the high but only 0.7% of the low workload windows.

The number of excluded people is reported. If the application does not work for someone, that is a result too.

## Paper or own addition

| Part | Paper or Kosch et al. | This study |
|---|---|---|
| Shapes, speed, trial length | Three shapes, slow and fast, 26 s | The same, slow only |
| Labels | No task is low, 1- to 3-back is high | The same, 3-back only |
| Answers | Spoken aloud | The same, because one gaze calculation passed the speech check |
| Models and thresholds | Four models, published thresholds | The same, plus fitted thresholds as an additional result |
| Gaze calculation | `gazetimation` | `head_compensated`, because `gazetimation` failed the speech check. `gazetimation` is reported next to it |
| Correction before each trial | Not described | Added. The gaze check also reports the gaze without it |
| Rating | NASA-TLX after each trial | One question with nine steps, as in Paas (1992), because it takes seconds |
| Order | No task first, the rest counterbalanced | Random, including the trials without a task |
| `repeat` condition | None | Added |
| Accuracy of the webcam application | Not reported | The purpose of the study |

## Steps

| Step | What it gives | Other people needed |
|---|---|---|
| 1. Correct the reports | A complete account of the dataset, repeatable numbers for this plan | No |
| 2. Speech check | How much speaking moves the gaze, and which calculation the main tests use | No |
| 3. Steadier vertical gaze | A measured improvement, or its limit | No |
| 4. Run the experiment in the application | Sessions with true labels, answers and ratings | No |
| 5. Evaluation, tested on invented data | Scores that cannot be adjusted to the result | No |
| 6. Smoothing, voting and uncertainty | Settings with a reason instead of assumptions | No |
| 7. Pilot | A session that works for people other than the developer | 2 or 3 |
| 8. Freeze settings and protocol | A published plan before the first test person | No |
| 9. Test sessions | The data | 15 |
| 10. Results and study page | The answer | No |

The steps build on each other, except step 6, which only has to be finished before step 8. New code goes into a package
`src/study/`, so that Phase 2A and 2B stay as they are. All existing tests have to pass after every step.

### 1. Correct the reports (done)

`docs/results.md` did not mention that the low workload trials were silent and always first. The simulations behind this
plan also had to become part of the project.

- **Files:** `src/data/loader.py` (order of the recordings), `src/evaluation/report.py`, new
  `src/evaluation/webcam_simulation.py`, `src/main.py` (command `simulate-study`), `docs/results.md`,
  `docs/paper_analysis.md`
- **Tests:** `test_data.py`: recording order from known timestamps. `test_webcam_simulation.py`: held-out people are
  never used for training, and a model that guesses succeeds in at most 5% of the simulated studies
- **Done when:** the command repeats the tables of this plan within 3 percentage points, and the report names both
  cues
- **Result:** the report names both cues. The first version of the tables was **not** repeated within 3 points,
  because it relied on a single random draw of the noise that turned out favorable. With the average of four draws,
  3-back is called high in 67% of the trials instead of 73%, and the chance that test 2 succeeds with 15 people is
  80% instead of 85%. If the effect is half as large, it is 41% instead of 51%. This plan now contains the new values

### 2. Speech check (done)

Look at a still point for six periods of 34 s, silent and speaking in turn. A digit at that point changes every 2 s, in
silence as well, so that only the speaking differs. The eyes do not move, so every movement of the gaze point that goes
with the mouth is an error. `python3.13 -m src.main speech-check` records it and prints the result.
[How to do it](webcam.md#speech-check)

- **Files:** `src/contracts.py`, `src/eye_tracking/gaze_estimation.py` and `src/recording.py` (record the eight face
  points behind the calculation and the opening of the mouth), `src/app.py`, `src/main.py` (command `speech-check`), new
  `src/study/speech_check.py`
- **Tests:** `test_speech_check.py`: a simulated face with a moving chin gives the shift that was put in, a still face
  gives none. `test_live.py`: older recordings stay readable
- **Measure:** the lips show when a digit was spoken. Its shift is the largest distance of the gaze point, during that
  movement, from the line between its places just before and after. The same is measured in silence, at the same moments
  after a digit appeared. The result is the root mean square over the digits, with the mean square of silence
  subtracted. An average or a median could hide a few large shifts
- **The check counts** if the lips moved with at least 20 of the 48 spoken digits and with at most 20% of the silent
  ones
- **Done when:** the shift per spoken digit is known for all gaze calculations, from at least 20 digits
- **Decision:** a calculation passes if the shift is at most **10% of the screen height** (18 mm on the laptop used so
  far). In the table above, shifts of that size raise the share of low workload trials called high by 3 percentage
  points, and shifts twice as large by 25. The result is unclear, and the check has to be repeated, if its 95% interval
  reaches from below 10% to above 15%. A calculation whose calibration error is above 3 degrees cannot pass. If no
  calculation passes, step 3 has to find one. If that fails too, answers are given by pressing a key instead of speaking
- **Precision:** simulated checks with 28 measured digits and the gaze noise of the third session always passed
  `gazetimation` and `head_compensated` with a true shift of 9 mm, and never with one of 27 mm. In between, chance has a
  say. The gaze of `gazetimation_arrow` was too noisy for a verdict in most cases
- **First recording:** no verdict, because the calibration of `gazetimation` was too inaccurate, and blinks left only 16
  digits for the others. The check then got 48 digits per condition instead of 28. The measure and all limits stayed
- **Second recording:** `gazetimation` fails with 128 mm (22 to 185). `head_compensated` passes with 17 mm (12 to 21),
  just below the limit. `gazetimation_fixed_mouth` stays unclear with 24 mm (16 to 30), and the calibration of
  `gazetimation_arrow` was too inaccurate ([numbers and causes](webcam.md#result-of-the-speech-check))
- **Consequence:** answers are spoken. The main tests use `head_compensated`, and `gazetimation` is reported next to it.
  Both recordings are from the same person, so in the pilot each person does the check

### 3. Steadier vertical gaze (first of two days recorded)

In the best session before this step, the paper's calculation followed 87% of the horizontal but only 29% of the
vertical movement (91% and 34% with the measure below). The first speech check showed two causes of a wrong gaze point
that need different remedies:

| Cause | Candidate | What is known |
|---|---|---|
| Speaking moves the chin and the corners of the mouth, and the calculation takes this for a head movement | Place these three points by the upper face. The rest of the paper's calculation stays | **Built** as `gazetimation_fixed_mouth`. The shift per spoken digit falls from 115 to 12 mm in the first recording and from 128 to 24 mm in the second. That is not enough for a pass, and its error after the trials is 7.2 degrees |
| The head moves. 1 mm shifts the gaze point of `gazetimation` by about 1 cm | A correction with the point shown before each trial | **Built.** In the first gaze check, it lowers the error after the trials for all four calculations, for `gazetimation` from 8.3 to 5.3 and for `head_compensated` from 3.8 to 2.2 degrees |
| | A narrower limit than 10 mm | **Built** with 5 mm. In the first gaze check, 95% of the frames could be used. People cannot hold less without a support, and it is not enough for `gazetimation` ([numbers](webcam.md#how-it-works)) |
| | A support for the head | Not measured. It must leave the chin free, because people speak |

`gazetimation_arrow` and `head_compensated` stay candidates as well. Every remedy is an addition of this project and not
part of the paper, and is reported as such. The published calculation is always reported next to it.

`python3.13 -m src.main gaze-quality` records a calibration, three trials without a task, one per shape, and the four
points again. It then compares all calculations with and without the correction. [How to do it](webcam.md#gaze-check)

- **Files:** `src/eye_tracking/calibration.py`, `src/eye_tracking/gaze_estimation.py`, `src/app.py`, new
  `src/study/gaze_quality.py`, `src/main.py` (command `gaze-quality`), `docs/webcam.md`
- **Tests:** `test_calibration.py`: the correction removes a constant shift and nothing else. `test_gaze_quality.py`:
  the gaze computed again from a recording equals the recorded gaze, and a simulated face whose eyes follow half of the
  vertical movement gets a share of 50%
- **Measure:** the share is the slope of a straight line through the gaze against the target. The first 2 s are left
  out, the target is delayed until it fits the gaze best, and the shares of all trials are averaged. The error is
  measured at the four points right after the last trial, with the correction from before it, and averaged over the
  recordings. Gaze with the head out of place is left out. All of this was fixed before the first recording with this
  command
- **Rule:** chosen by the error of the gaze and the speech check, never by workload results, and only with development
  recordings
- **Done when:** in six trials without a task on two different days, the gaze follows at least **70% of the vertical
  movement**, with at most 3 degrees of error after a block. In the simulation, balanced accuracy (no task against all
  three n-back levels) is 0.65 with the full vertical movement, 0.65 with 70% and 0.60 with 29%. After two rounds of
  changes, the best calculation is kept and its numbers are reported
- **First day:** only `head_compensated` reaches the goal, with 92% and 2.2 degrees
  ([numbers](webcam.md#result-of-the-gaze-check-first-of-two-days)). Three trials on another day are missing

### 4. Run the experiment in the application

`plan-session P01` writes the order, the digits and the answer sheet. `experiment P01` runs them. Each block is a
recording of its own with its own calibration, so the replay works as before, and a crash costs one block at most. The
digits are generated by the voice of macOS as one sound file per trial, without a new library. This was tried out. The
instructions ask people to look at the target itself. In the first gaze check, the person looked ahead of it by 0.3 to
0.5 s, which people in the dataset hardly ever do. The delay between target and gaze is therefore shown for every trial.

- **Files:** new `src/study/plan.py` and `src/study/secondary_task.py`, `src/app.py`, `src/recording.py` (participant,
  role, condition, block, position, rating, answers), `src/visualization/dashboard.py` (rating), `src/main.py`,
  `configs/config.yaml` (section `study`)
- **Tests:** `test_study_plan.py`: the three rules for the order hold for 200 participants, and the same code gives the
  same plan. `test_secondary_task.py`: the answers match the example of Kosch et al., and the digits are 2.5 s apart.
  `test_live.py`: a simulated session is complete, `repeat` never gets the label of `none` or `3-back`, and nothing but
  the target is shown
- **Done when:** a simulated session replays with no difference, and a real one by the developer takes at most 35
  minutes with at most 1% dropped frames

### 5. Evaluation, tested on invented data

Written before real data exist, so that no choice can depend on them.

- **Files:** new `src/study/evaluation.py`, `src/main.py` (command `evaluate-study`)
- **Tests:** `test_study_evaluation.py`: perfect decisions score 1, guessing scores 0.5 and succeeds in at most 5% of
  1000 invented studies, an undecided trial counts half, and no model is trained with a study participant
- **Done when:** the command refuses development and pilot sessions, sessions with other settings, and a study with
  fewer people than planned

### 6. Smoothing, voting and uncertainty

The paper names smoothing and voting but gives no values, so the present ones are assumptions. The dataset can compare
them without touching test data: smoothing over 1, 4, 8 and 15 frames, windows of 4, 8 and 12 s, 1 to 9 votes. Two
questions are new: do scores turned into probabilities match the real frequencies, and does withholding uncertain
answers help?

- **Files:** `src/evaluation/webcam_simulation.py`, `docs/webcam.md`
- **Tests:** `test_webcam_simulation.py`: probabilities are fitted inside the training folds only
- **Done when:** a table shows balanced accuracy, delay and withheld answers for each setting. A default changes only if
  balanced accuracy rises by at least 0.03 and the 95% interval of the gain lies above zero

### 7. Pilot

Two or three people do the whole session. Their workload results are not used to change anything.

- **Files:** `docs/study/pilot.md`, with numbers only
- **Go if** all of these hold, otherwise fix the cause and test with new people:
  - At least 80% of the blocks reach an error of 3 degrees or less within three calibrations.
  - At least 90% of the trials get a decision.
  - Each person passes the speech check, gives at least 90% right answers in `repeat`, and rates `3-back` as harder than
    `repeat`.
  - No session takes longer than 40 minutes.

### 8. Freeze settings and protocol

- **Files:** `docs/study/protocol.md`, `docs/study/consent_form.md`, `configs/study_freeze.json` (hash of the settings)
- **Tests:** `test_study_evaluation.py`: a session recorded with other settings is refused
- **Done when:** all three files are on GitHub with the tag `phase-2c-protocol`, before the first test person

### 9. Test sessions

Until the last session, only the completeness of the data and the error of the gaze are looked at.

- **Done when:** 15 people have at least two valid blocks each

### 10. Results and study page

One page per session and one for the whole study, written by a command as plain files. No server is needed.

- **Files:** new `src/study/report.py`, `src/visualization/figures.py`, `src/main.py` (command `report-study`),
  `docs/study/results.md`, `README.md`
- **Tests:** `test_study_report.py`: the same recordings give the same files twice
- **Done when:** gaze and workload have separate sections, every score has an interval, and both main tests are reported
  whatever their result

## Risks

| Risk | What it would do | Answer |
|---|---|---|
| Speaking moves the gaze point | Looks like workload | A gaze calculation that passed the speech check, `repeat` condition, opening of the mouth recorded |
| People look ahead of the target | The gaze differs from the dataset for a reason other than workload | Instruction, practice trials, delay shown for every trial |
| The model does not carry over from the infrared tracker to the webcam | Result near chance | A valid result. With 15 people the interval is about 0.1 wide on each side, which shows how large an effect can still be |
| Settings chosen with test people | Scores too good | Roles in the recording, frozen settings, evaluation refuses everything else |
| Answers withheld more often at high workload | Scores of a selection | Undecided trials count half, shares reported per condition |
| 3-back is too hard and people give up | Wrong label | Ratings, share of answers, rule for leaving people out |
| Practice and tiredness | A trend over the session | Random order, practice trials, breaks |
| Same laptop, room and light for everyone | Result holds only for this setup | Stated as a limit |
| `n_back = 0` already means "no task" | `repeat` gets the wrong label | Condition in its own column, with a test |
| New columns make old recordings unreadable | Lost development data | Read them as before, with a test |
| Sound delays the drawing loop | Target jerks | One sound file per trial, played by its own process |
| Recordings are personal data | Harm to participants | Codes instead of names, the list of names on paper, no sound or video, recordings never in git, deletion on request |

## To decide

1. **Number of people**, before step 4. The plan aims at 15. With fewer than 10, the experiment should be called a pilot
   study.
2. **Ethics approval**, before step 7. If the work belongs to a university course or thesis, its rules decide whether
   approval is needed.
3. **Language of the digits**, before step 4. It should be the native language of the participants and the same for
   all, since a foreign language adds workload.

## Where the numbers come from

Unless stated otherwise, `python3.13 -m src.main simulate-study` computes the numbers from the dataset of Kosch et al.
([all tables](results/study_simulation.md)): slow trials reduced to 30 Hz with simulated noise of 1% of the screen
width, windows of 8 s, one decision per trial, each of the 17 people held out once, average of four random draws of the
noise. For the number of test people, people and trials were drawn at random from these results. For speaking, a digit
moved the vertical gaze once every 2.5 s.

Some numbers do not come from that command, because they need recordings of a person, which are private:

- The movement of the chin was simulated with the face model of `gazetimation` and the calibration of the
  [third session](webcam.md#sessions-with-a-person), for the middle of the screen.
- The precision of the speech check was estimated by adding known shifts to the gaze of that session at 13 still points,
  100 checks for each size.
- The results of the two speech checks and of the gaze check come from the commands `speech-check` and `gaze-quality`.
  Their causes, and the delay between target and gaze, were examined afterwards with the recorded values.

Real webcam gaze has more errors than this, and the numbers rest on 17 people. 15 test people are therefore a lower
limit and not a guarantee.

Sources: [Dell'Acqua et al. (2025)](https://doi.org/10.3390/bdcc9110288),
[Kosch et al. (2018)](https://doi.org/10.1145/3173574.3174010), and for the rating Paas (1992), *Journal of Educational
Psychology* 84, 429-434.
