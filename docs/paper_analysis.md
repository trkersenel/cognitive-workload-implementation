# Paper analysis

**Reference paper.** Dell'Acqua, Garofalo, La Rosa, Villari. *Your Eyes Under Pressure: Real-Time
Estimation of Cognitive Load with Smooth Pursuit Tracking.* Big Data and Cognitive Computing 9(11), 288,
2025. [doi:10.3390/bdcc9110288](https://doi.org/10.3390/bdcc9110288) (CC BY 4.0). Its correction notice
only concerns the funding statement.

**Source of the dataset and baseline.** Kosch, Hassib, Woźniak, Buschek, Alt. *Your Eyes Tell: Leveraging
Smooth Pursuit for Assessing Cognitive Workload.* CHI 2018.
[doi:10.1145/3173574.3174010](https://doi.org/10.1145/3173574.3174010)

Every claim below carries its source:

| Tag | Meaning |
|---|---|
| **[P]** | Stated in the reference paper, sections 2 to 5 read in full; figures not examined |
| **[K]** | Stated in Kosch et al. 2018, read in full |
| **[D]** | Derived here. An inference, not a claim of either paper |
| **[?]** | Not stated. Must be decided and marked as an assumption |

## 1. What belongs to which category

| Component | Category |
|---|---|
| Kosch model: distance to the target, moving average, linear SVM | Implemented and evaluated [P] |
| Kalman filter (KF) model: distance to the prediction, statistics, SMOTE, SVM | Implemented and evaluated [P] |
| B-spline approximation: spline deviation, fixed threshold | Implemented and evaluated [P] |
| Adaptive thresholding: threshold chosen from the axis correlation | Implemented and evaluated [P] |
| Webcam gaze with `gazetimation`, 30 Hz, smoothing, majority vote, color indicator | Real-time application only. Example trajectories, **no accuracy reported** [P] |
| Federated learning with Flower, FedAvg, optional FedPer layers, TLS, differential privacy | Described as implemented, **no experiment reported** [P] |
| Extended Kalman filter | Background only; the model is described as a KF [P] |
| EEG, GSR and HRV signals, transformers, mobile federated deployment, field studies | Future work [P] |

## 2. Dataset

| Property | Value | Source |
|---|---|---|
| Participants recorded | 20 (9 female, 11 male, aged 22 to 34) | [P][K] |
| Excluded | 9 (corrupted files), 11 and 17 (poor calibration, found by visual inspection) | [P] |
| Design | 3 trajectories x (one 0-back trial, slow only + 3 n-back levels x 2 speeds) = 21 trials | [P][K] |
| Speeds | 450 and 650 px/s | [P][K] |
| Instances | 357 = 17 participants x 21 trials: 51 low, 306 high | [P], split [D] |
| Trial length | 26 s | [P]; Kosch et al. say 25 to 30 s |
| Values per instance | 6000 = 24 s at 250 Hz | [P][D] |
| Eye tracker | SMI RED250, 250 Hz, unfiltered | [P][K] |
| Screen | 1680 x 1050 px, viewed from about 50 cm | [K] |
| Label | Low = 0-back; high = 1-, 2- or 3-back | [P][K] |

**Availability problem.** The paper cites `github.com/tkosch/your-eyes-tell`, accessed on 5 September 2025.
On 2026-12-22 that address returned 404. File format, column names, units and licence are unknown. The
paper links no code of its own.

## 3. Processing stages

### 3.1 Kosch model (needs the target)

| Stage | Input | Output | Source |
|---|---|---|---|
| Discard the first 2 s | 26 s trial | 24 s, 6000 samples | [K]; fits 26 s and 6000 samples [D] |
| Min-max normalization per axis, with parameters taken from the target and applied to both | Gaze and target in px, (n, 2) each | Normalized gaze and target | [P] |
| Euclidean distance, gaze to target | Two (n, 2) arrays | (n,) | [P] |
| Moving average, 250 samples (1 s), stride 1 | (n,) | 6000 values | [P]; edge handling [?] |
| Linear SVM | 6000 values | Low or high | [P] |

### 3.2 Kalman filter model (no target)

| Stage | Input | Output | Source |
|---|---|---|---|
| Kalman filter | Gaze (n, 2) | Predicted gaze (n, 2) | [P]; motion model and noise [?] |
| Euclidean distance, measured gaze to predicted state | Two (n, 2) arrays | (n,) | [P] |
| Statistics "including" mean, standard deviation, interquartile range | (n,) | Feature vector | [P]; the list may be longer |
| SMOTE on the training data | Training features | Balanced training features | [P] |
| A new SVM | Feature vector | Low or high | [P]; kernel [?] |

### 3.3 B-spline model (no target)

| Stage | Input | Output | Source |
|---|---|---|---|
| Split into short segments | Gaze (n, 2) | Segments | [P]; length [?] |
| Cubic B-spline fitted to x and y separately | Segment | Fitted segment | [P]; knots and smoothing [?] |
| Mean Euclidean deviation, actual to fitted | Segment and fit | One scalar | [P] |
| Fixed threshold | Scalar | Low or high | [P]; value [?] |

### 3.4 Adaptive thresholding (extends 3.3)

| Pearson r between x and y | Described shape | Threshold |
|---|---|---|
| r > 0.8 | Smooth, arc-like (circular) | 0.0203 |
| 0.6 to 0.8 | Oscillatory (sinusoidal) | 0.0252 |
| r < 0.6 | Orthogonal or piecewise linear (rectangular) | 0.0272 |

All values are [P], and the authors call them heuristic. Joining the two lists into one table is [D]: the
paper gives thresholds per trajectory and correlation ranges per shape, and never combines them.

### 3.5 Real-time application

| Stage | Input | Output | Source |
|---|---|---|---|
| Webcam and `gazetimation` | Video | Gaze stream, 30 Hz | [P] |
| Temporal smoothing | Gaze stream | Smoothed stream | [P]; method [?] |
| Classification on sliding windows | Window | Low or high | [P]; window and step [?]. The text suggests the adaptive B-spline model [D] |
| Majority vote | Recent decisions | Stable decision | [P]; vote length [?] |
| Color indicator | Decision | Green = low, red = high, gray = uncertain or invalid | [P]; rule for gray [?] |

## 4. Evaluation in the paper

- Leave-one-group-out by participant; metrics averaged across folds. [P]
- Kosch model trained separately for each trajectory and speed (Table 1). [P]
- One-way ANOVA on accuracy over **five** cross-validation folds, then Tukey HSD: Kosch above KF and
  B-spline (p < 0.01), no significant difference from adaptive thresholding (p = 0.08). [P]
- About 2 ms per segment for the adaptive model; hardware not stated. [P]

These are the paper's numbers, kept as reproduction targets. **This repository has produced no results.**

| Table 2: model | Accuracy | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|
| Kosch | 0.82 | 0.90 | 0.90 | 0.90 | 0.26 |
| KF-based | 0.68 | 0.94 | 0.67 | 0.77 | 0.30 |
| B-spline | 0.68 | 0.94 | 0.68 | 0.79 | 0.29 |
| Adaptive thresholding | 0.75 | 0.94 | 0.75 | 0.83 | 0.36 |

| Table 1: Kosch model | Accuracy | Precision | Recall | F1 | MCC |
|---|---|---|---|---|---|
| Circular, slow | 0.74 | 0.85 | 0.75 | 0.77 | 0.44 |
| Circular, fast | 0.84 | 0.93 | 0.86 | 0.88 | 0.61 |
| Rectangular, slow | 0.71 | 0.88 | 0.75 | 0.77 | 0.31 |
| Rectangular, fast | 0.90 | 0.97 | 0.90 | 0.92 | 0.76 |
| Sinusoidal, slow | 0.76 | 0.88 | 0.82 | 0.82 | 0.41 |
| Sinusoidal, fast | 0.97 | 0.97 | 1.00 | 0.98 | 0.88 |

## 5. Issues found while reading

All of these are **[D]** and should be tested in Phase 2, not taken as established.

1. **The two tables use different protocols.** Averaging Table 1 gives MCC 0.57, not the 0.26 in Table 2.
   All four rows of Table 2 match a single confusion matrix over 51 low and 306 high trials to within 0.01.
   So Table 2 appears to pool all 357 trials, while Table 1 uses separate models. Both must be reproduced.
2. **No model in Table 2 beats a constant answer on accuracy.** Always answering "high" gives accuracy
   0.857, F1 0.923 and MCC 0. MCC above 0 shows the models do carry information, so MCC leads and the
   majority baseline is reported everywhere.
3. **Speed is confounded with workload in the fast conditions.** 0-back trials exist only at the slow speed
   [P]. The low class of a "fast" condition can therefore only come from slow trials, and a classifier may
   detect speed instead of workload. The fast conditions are the ones with the high scores in Table 1.
4. **The correlation rule depends on segment length and sign.** On an ideal circle, 45° arcs give r > 0.8
   only 41% of the time, because r is negative on half of the circle. With |r| it is 82%. A full circle has
   r = 0 and would be read as rectangular. The paper does not say whether it uses |r|.
5. **Normalization is unclear for the target-free models.** The paper normalizes with the target's range,
   which is unknown without a target. The thresholds near 0.02 only make sense in one specific scale.
6. **The thresholds may be tuned on the test data.** The paper does not say how they were separated from
   evaluation. Report the published values and values chosen inside each training fold.
7. **SMOTE must stay inside the training folds.** Applied earlier, synthetic trials would leak test data.
8. **Five folds and leave-one-participant-out do not match.** With 17 participants there are 17 folds. The
   five folds of the ANOVA are not explained. Its independence assumption also fails, because all models
   are scored on the same folds.

### Webcam input is not equivalent to the eye tracker

| | Dataset | Webcam |
|---|---|---|
| Sampling rate | 250 Hz [P] | 30 Hz [P] |
| Device | Dedicated eye tracker, calibrated per session [K] | RGB camera with estimated landmarks |
| Coordinates | Screen | Camera image, so a mapping to the screen is needed [D] |

The paper reports no webcam accuracy. Thresholds and SVMs fitted on the dataset cannot be assumed to
transfer. Windows are configured in **seconds**: one second is 250 samples in the dataset and about 30 from
the webcam.

## 6. Open questions

The paper does not answer these. Each is a `null` in [`configs/config.yaml`](../configs/config.yaml), and the
code refuses to use a `null`. Phase 2 starts by agreeing on an assumption for each.

| # | Missing detail | Config key |
|---|---|---|
| 1 | Treatment of blinks and lost samples | `preprocessing.missing_samples` |
| 2 | How trials reach exactly 6000 values, including the edges of the moving average | `preprocessing.length_alignment` |
| 3 | SVM regularization and feature scaling, Kosch model | `kosch.svm_c`, `kosch.standardize` |
| 4 | Normalization without a target | `kalman.normalization`, `bspline.normalization` |
| 5 | KF motion model, process noise, measurement noise | `kalman.state_model`, `kalman.process_noise`, `kalman.measurement_noise` |
| 6 | Whether the KF distance is smoothed before the statistics | `kalman.smooth_distance` |
| 7 | SMOTE neighbours | `kalman.smote_neighbors` |
| 8 | SVM kernel, regularization and feature scaling, KF model | `kalman.svm_kernel`, `kalman.svm_c`, `kalman.standardize` |
| 9 | Segment length, knots, smoothing factor | `bspline.segment_s`, `bspline.n_interior_knots`, `bspline.smoothing_factor` |
| 10 | Fixed threshold of the plain B-spline model | `bspline.threshold` |
| 11 | How segment decisions become one trial decision | `bspline.trial_aggregation` |
| 12 | Whether r or its absolute value selects the threshold | `bspline.adaptive.absolute_correlation` |
| 13 | Calibration, smoothing, window, step, vote length and the rule for "uncertain" | `webcam.calibration`, `realtime.*` |
