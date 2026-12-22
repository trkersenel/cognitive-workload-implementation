# Phase 2A: reproduction results

All numbers come from the public recordings of Kosch et al. (2018). Every table and figure is generated
from saved predictions ([all tables](results/tables.md)). Unless stated otherwise, a score is the mean over
the 17 held-out participants. Settings the paper does not give were fixed before any score was computed.

## Summary

1. **The Kosch model is reproduced.** Two of the six conditions of Table 1 match in all five scores. The
   other four differ by 0.01 to 0.03 in accuracy.
2. **The Kalman model is reproduced approximately**: MCC 0.29, paper 0.30. Recall is lower, 0.60 instead
   of 0.67.
3. **The B-spline models are reproduced only in part.** MCC is close for the fixed threshold (0.27, paper
   0.29) and lower for the adaptive one (0.24, paper 0.36). Recall is less than half the published value.
   The adaptive rule does not beat the fixed threshold here.
4. **The scores are weak evidence for measuring workload.** A rule that never looks at a gaze position gets
   MCC 0.31, and target speed alone explains most of the high scores in the fast conditions.

![MCC of every model](results/model_comparison.png)

## Two variants of the dataset

The paper does not mention lost samples, skipped samples or recordings that end early. Everything is
therefore evaluated twice:

| | `as_published` | `controlled` |
|---|---|---|
| Purpose | Literal reading of the paper | Removes artifacts that reveal the label |
| Gaze matched with the target | By row | By timestamp |
| Lost samples | Stay (0, 0), as recorded | Interpolated |
| Last 2 s of each trial | Kept | Dropped |

## Compared with the paper

Variant `as_published`, one model for all 357 trials (Table 2 of the paper):

| Model | | Accuracy | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|---|
| Kosch | paper | 0.82 | 0.90 | 0.90 | 0.90 | 0.26 |
| | here | 0.83 | 0.90 | 0.91 | 0.90 | 0.28 |
| Kalman | paper | 0.68 | 0.94 | 0.67 | 0.77 | 0.30 |
| | here | 0.62 | 0.94 | 0.60 | 0.69 | 0.29 |
| B-spline | paper | 0.68 | 0.94 | 0.68 | 0.79 | 0.29 |
| | here, mean of published thresholds | 0.42 | 0.94 | 0.33 | 0.43 | 0.27 |
| | here, threshold from training folds | 0.55 | 0.96 | 0.50 | 0.61 | 0.29 |
| B-spline adaptive | paper | 0.75 | 0.94 | 0.75 | 0.83 | 0.36 |
| | here, published thresholds | 0.40 | 0.93 | 0.31 | 0.41 | 0.24 |
| | here, thresholds from training folds | 0.58 | 0.96 | 0.53 | 0.65 | 0.31 |
| Always "high" | | 0.86 | 0.86 | 1.00 | 0.92 | 0.00 |

With 17 participants, the 95% interval of each MCC reaches about 0.1 to 0.13 in both directions. Differences
of a few hundredths between models, here or in the paper, cannot be told apart from chance. No model beats the constant answer
on accuracy.

Kosch model per condition (Table 1 of the paper), accuracy and MCC:

| Condition | Accuracy, paper | here | MCC, paper | here |
|---|---|---|---|---|
| Circular, slow | 0.74 | 0.72 | 0.44 | 0.41 |
| Circular, fast | 0.84 | 0.81 | 0.61 | 0.53 |
| Rectangular, slow | 0.71 | 0.71 | 0.31 | 0.31 |
| Rectangular, fast | 0.90 | 0.91 | 0.76 | 0.78 |
| Sinusoidal, slow | 0.76 | 0.79 | 0.41 | 0.47 |
| Sinusoidal, fast | 0.97 | 0.97 | 0.88 | 0.88 |

**Statistics.** The paper finds Kosch above Kalman and B-spline (p < 0.01) but not significantly above the
adaptive model (p = 0.08). Here Kosch is above Kalman (p = 0.013) and both B-spline models (p < 0.001) in
accuracy. As accuracy rewards answering "high", this ranking says little about detecting workload.

## Why the results differ

**Kosch: how the moving average starts.** Padding with zeros instead of averaging the available samples
brings the average difference from Table 1 from 0.017 to 0.013. The remaining differences are one to three
trials per condition. The check also settles an open question: dropping the *first* 2 s is what the authors
did. Keeping the first 24 s instead gives a difference of 0.064.

**Kalman: unknown noise and random oversampling.** Across all tested settings with scaled features, MCC
stays between 0.17 and 0.33. The random seed of SMOTE alone moves accuracy between 0.58 and 0.63. The
published values are within reach, but nothing identifies the authors' settings.

**B-spline: segment length and trial decision.** Neither is given in the paper, and they decide the result.
With the published thresholds:

| Setting | Accuracy, adaptive | MCC, adaptive |
|---|---|---|
| 0.5 s segments | 0.18 | 0.04 |
| 1 s segments (assumption used here) | 0.40 | 0.24 |
| 2 s segments | 0.62 | 0.26 |
| 4 s segments | 0.81 | 0.37 |
| 1 s, average deviation instead of majority vote | 0.76 | 0.33 |
| Paper | 0.75 | 0.36 |

The published result is plausible for other settings. Choosing them now because they match would be tuning
on the test data, so the assumption stays. In all ten spline settings tested with the published thresholds,
the adaptive rule is at most 0.02 better in MCC than the fixed threshold. Its advantage in the paper (0.07)
could not be confirmed.

## What the models may really measure

### Signal loss at the end of a trial

Many recordings of high workload trials lose the eyes before the end. This rule uses nothing else: *answer
"high" if the eyes were lost for most of the last second*. It is right for 45% of the high and 98% of the
low workload trials, and gets **MCC 0.31**, as much as the published Kosch, Kalman and B-spline models.

The Kosch model depends on this part of the signal. One change at a time, MCC on all trials:

| Change to `as_published` | Kosch | Kalman | B-spline* | Adaptive* |
|---|---|---|---|---|
| None | 0.28 | 0.29 | 0.29 | 0.31 |
| Drop the last 2 s | **-0.04** | 0.22 | 0.27 | 0.31 |
| Drop 2 s more at the start | 0.29 | 0.27 | 0.26 | 0.29 |
| All artifacts controlled | **0.00** | 0.31 | 0.27 | 0.30 |

\* Thresholds from the training folds.

The Kalman and B-spline models keep their score without these artifacts, but not all of it measures workload,
as the next section shows.

### Target speed

Trials without a secondary task exist only at the slow speed. In every "fast" condition, all low workload
trials are therefore slow and all high workload trials are fast. The control replaces the low class by slow
trials *with* a secondary task. Both classes then have a high workload, and a workload detector should score
about 0. Averages over the fast conditions and three such replacements, variant `controlled`:

| MCC | Kosch | Kalman | B-spline* | Adaptive* |
|---|---|---|---|---|
| Fast conditions as in the paper | 0.76 | 0.58 | 0.44 | 0.50 |
| Control: only the speed differs | **0.66** | 0.24 | 0.13 | 0.18 |
| Slow conditions, where speed is no cue | 0.19 | 0.34 | 0.19 | 0.14 |

The high scores for fast trajectories, such as 0.97 accuracy for the fast sine, are largely explained by
speed. The all-trials scores contain the same cue, because half of the high workload trials are fast and no
low workload trial is.

The slow conditions have neither cue once the artifacts are controlled. All models stay above 0 there, and
the Kalman model does best (0.34). This supports the paper's claim that workload can be estimated without
knowing the target, at a modest level.

![MCC per condition](results/conditions.png)

## Differences between participants

MCC ranges from 0 or below to above 0.7 between held-out participants for every model. A model that works on
average can fail for a single user, which matters for any real-time use.

![MCC per participant](results/participants.png)

## Decisions and errors

![Confusion matrices](results/confusion_matrices.png)

## Runtime

Average time to classify one trial of 24 s on a MacBook Air M1, from preprocessed gaze to the decision:
Kosch 0.7 ms, Kalman 6.0 ms, B-spline 3.7 ms, adaptive B-spline 3.5 ms. That is about 0.15 ms per
one-second segment. The paper reports about 2 ms per segment, without naming its hardware or segment
length. All models are fast enough for real time.

![Runtime](results/runtime.png)

## Still unresolved

These details are not in the paper. The authors could settle them.

| # | Question | Effect here |
|---|---|---|
| 1 | Segment length of the B-spline model, and how segments become a trial decision | Large: accuracy 0.18 to 0.83 |
| 2 | Threshold of the non-adaptive B-spline model | Large |
| 3 | Whether the published thresholds were chosen on the evaluated trials | Unknown, would favor the paper's scores |
| 4 | Spline knots or smoothing | Medium: accuracy 0.29 to 0.52 |
| 5 | Normalization when the target is unknown | Large for B-spline, small for Kalman |
| 6 | Kalman motion model, noise values, further statistics | Small to medium |
| 7 | SVM settings, SMOTE settings and random seed | Small to medium |
| 8 | Treatment of lost samples, skipped samples and early endings | Decisive for Kosch on all trials |
| 9 | Edges of the moving average | Small |
| 10 | Which five folds the ANOVA used | Prevents an exact comparison |
| 11 | Whether \|r\| or r selects the threshold | Small |
