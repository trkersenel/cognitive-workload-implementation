# Paper analysis

**Reference paper.** Dell'Acqua, Garofalo, La Rosa, Villari. *Your Eyes Under Pressure: Real-Time
Estimation of Cognitive Load with Smooth Pursuit Tracking.* Big Data and Cognitive Computing 9(11), 288,
2025. [doi:10.3390/bdcc9110288](https://doi.org/10.3390/bdcc9110288) (CC BY 4.0)

**Source of the dataset and baseline.** Kosch, Hassib, Woźniak, Buschek, Alt. *Your Eyes Tell: Leveraging
Smooth Pursuit for Assessing Cognitive Workload.* CHI 2018.
[doi:10.1145/3173574.3174010](https://doi.org/10.1145/3173574.3174010)

## 0. How reliable is this document?

**The full text of the reference paper has not been read yet.** MDPI refused automated access while this
was written. The analysis rests on the published abstract, on passages of the article returned by a web
search index, and on the full text of Kosch et al. Every claim carries a tag:

| Tag | Source | Confidence |
|---|---|---|
| **[A]** | Abstract of the reference paper (Crossref) | High |
| **[E]** | Excerpt of the reference paper seen through a search index, without its surrounding text | Medium: check against the PDF |
| **[K]** | Kosch et al. 2018, full text read | High, but it describes the *original* study |
| **[D]** | Derived here from the facts above | An inference, not a claim of either paper |
| **[?]** | Not found | Must be resolved, never guessed |

Checking every [E] and [?] against the PDF is the first Phase 2 task ([roadmap](roadmap.md), M0).

## 1. What belongs to which category

| Component | Category | Tag |
|---|---|---|
| Kosch model: gaze-to-target distance, moving average, linear SVM | Implemented and evaluated | [E] |
| Kalman filter (KF) model: gaze-to-prediction distance, statistics, SVM | Implemented and evaluated | [A][E] |
| B-spline approximation: spline deviation, threshold | Implemented and evaluated | [A][E] |
| B-spline with adaptive thresholding: threshold chosen from the axis correlation | Implemented and evaluated | [E] |
| Leave-one-group-out cross-validation by participant | Evaluation | [E] |
| Webcam gaze through the `gazetimation` library, 30 Hz | Real-time application only | [E] |
| Temporal smoothing and majority vote over sliding windows | Real-time application only | [E] |
| Federated learning (Flower, FedAvg, optional FedPer layers, TLS, differential privacy) | Proposed architecture; no experimental result found | [A][E] |

No excerpt reports an accuracy measured with the webcam. Until the PDF shows otherwise, the webcam
application counts as a demonstration, not a validated result.

## 2. Dataset

| Property | Value | Tag |
|---|---|---|
| Participants recorded | 20 (9 female, 11 male, aged 22 to 34) | [K][E] |
| Excluded by Kosch et al. | 2, IDs not given | [K] |
| Excluded by the reference paper | 3: one with corrupted files (ID **[?]**), candidates 11 and 17 for calibration problems | [E] |
| Design | 3 trajectories (rectangular, circular, sinusoidal) x 2 speeds x 4 levels (no task, 1-, 2-, 3-back) | [K] |
| Trials per participant | 21: per trajectory, one 30 s baseline plus 6 n-back trials | [K] |
| Instances used | 357, which equals 17 participants x 21 trials | [E][D] |
| Values per instance | 6000, i.e. 24 s at 250 Hz | [E][D] |
| Eye tracker | SMI RED250, 250 Hz, no filter applied | [K] |
| Screen | 22 inch, 1680 x 1050 px, viewed from about 50 cm | [K] |
| Binary label | Low = no secondary task; high = 1-, 2- or 3-back | [K][E] |

**Availability problem.** The paper points to `github.com/tkosch/your-eyes-tell`. On 2026-12-22 that
repository returned 404, and so did the dataset page on the first author's website. File format, column
names, units and licence are therefore all **[?]**.

## 3. Processing stages

### 3.1 Shared preprocessing

| Stage | Input | Output | Tag |
|---|---|---|---|
| Exclude participants | 20 participants | 17 participants, 357 trials | [E] |
| Discard trial onset | Raw trial | Trial without its first 2 s | [K]; whether the reference paper repeats it is [?] |
| Treat blinks and lost samples | Trial with gaps | Trial without gaps | [?] |
| Normalize coordinates | Gaze and target in px | Normalized gaze and target | [K][E]; formula [?] |

### 3.2 Kosch model (needs the target trajectory)

| Stage | Input | Output | Tag |
|---|---|---|---|
| Euclidean distance, gaze to target | Two (n, 2) arrays | Distance signal (n,) | [K][E] |
| Moving average, 250 samples = 1 s, stride 1 | (n,) | Smoothed signal, 6000 values | [K][E] |
| Linear SVM, leave-one-group-out | 357 x 6000 | Low or high | [K][E] |

### 3.3 Kalman filter model (no target needed)

| Stage | Input | Output | Tag |
|---|---|---|---|
| Kalman filter as a virtual reference path | Gaze (n, 2) | Predicted gaze (n, 2) | [E] |
| Euclidean distance, gaze to prediction | Two (n, 2) arrays | Distance signal (n,) | [E] |
| Mean, standard deviation, interquartile range | (n,) | Feature vector | [E]; the text says "including", so the list may be longer |
| New linear SVM, leave-one-group-out | Feature vectors | Low or high | [E] |

### 3.4 B-spline model (no target needed)

| Stage | Input | Output | Tag |
|---|---|---|---|
| Split into short segments | Gaze (n, 2) | Segments | [E]; length [?] |
| Fit a cubic B-spline to x and y separately | Segment | Fitted segment | [E]; knots and smoothing [?] |
| Mean Euclidean deviation, actual to fitted | Two segments | One scalar | [E] |
| Threshold the scalar | Scalar | Low or high | [E]; value [?] |

### 3.5 Adaptive thresholding (extends 3.4)

| Stage | Input | Output | Tag |
|---|---|---|---|
| Pearson correlation between the x and y spline components | Fitted segment | r in [-1, 1] | [E] |
| Choose the threshold from r | r | 0.0203 (circular), 0.0252 (sinusoidal) or 0.0272 (rectangular) | [E]; the mapping from r is [?] |
| Threshold the deviation | Scalar and threshold | Low or high | [E] |

The authors describe these thresholds as heuristic, not optimally calibrated [E].

### 3.6 Real-time application

| Stage | Input | Output | Tag |
|---|---|---|---|
| Webcam capture and `gazetimation` | Video | Gaze stream at 30 Hz | [E] |
| Temporal smoothing | Gaze stream | Smoothed stream | [E]; method [?] |
| Workload classification on sliding windows | Window | Low or high | [E]; which model, window and step [?] |
| Majority vote | Recent decisions | Stable decision | [E]; vote length [?] |

## 4. Results reported by the paper

These are the paper's numbers **[E]**, kept as reproduction targets. **Nothing in this repository has
been measured yet.**

| Model | Accuracy | F1 | MCC |
|---|---|---|---|
| Kosch model | 0.82 | 0.90 | 0.26 |
| KF-based | [?] | 0.77 | 0.30 |
| B-spline approximation | 0.68 | 0.79 | 0.29 |
| B-spline, adaptive thresholding | 0.75 | [?] | 0.36 |

Also reported: about 2 ms per segment for the adaptive B-spline; accuracy differences against the Kosch
model of p < 0.01 for the KF and B-spline models and p = 0.08 for the adaptive one. The statistical test
used is [?]. The paper treats MCC as the more trustworthy metric because the classes are imbalanced.

## 5. Threats to validity to handle in Phase 2

All four are **[D]**: inferences to test once data is available, not statements from either paper.

1. **Accuracy is a weak metric here.** The design gives 3 low and 18 high trials per participant, so 51
   low and 306 high. Always answering "high" would score accuracy 0.857, F1 0.923 and MCC 0. That beats
   the Kosch model's reported accuracy and F1. Every experiment must report this majority baseline and
   lead with MCC.
2. **Workload may be confounded with speed.** Kosch et al. ran the no-task baseline at the slow speed
   only (450 px/s). A "fast" condition then has no low-workload trial of its own. If the slow baseline is
   reused, a classifier can succeed by detecting speed. This matters most for the high per-condition
   scores on fast trajectories.
3. **The thresholds may be tuned on the test data.** If the three values were picked on all 357 trials,
   the reported MCC is optimistic. Report two versions: the paper's fixed thresholds, and thresholds
   selected inside each training fold.
4. **"Trajectory-independent" has a limit.** The adaptive method does not need the target path, but its
   thresholds are tied to three known shapes. Behaviour on other movements is untested.

### Webcam input is not equivalent to the eye tracker

| | Dataset | Webcam |
|---|---|---|
| Sampling rate | 250 Hz [K] | about 30 Hz [E] |
| Device | Infrared remote tracker, calibrated per session [K] | RGB camera with estimated landmarks |
| Coordinates | Screen | Camera image, so a mapping to the screen is needed [D] |

Thresholds and SVMs fitted on the dataset cannot be assumed to transfer. Windows are therefore configured
in **seconds**: one second is 250 samples in the dataset and about 30 from the webcam.

## 6. Open questions

Each item is a `null` in [`configs/config.yaml`](../configs/config.yaml), and the code refuses to use a
`null` value.

| # | Missing detail | Config key |
|---|---|---|
| 1 | ID of the participant with corrupted files | `dataset.corrupted_participant` |
| 2 | Whether the first 2 s are discarded as in Kosch et al. | `preprocessing.discard_onset_s` |
| 3 | Normalization formula | `preprocessing.normalization` |
| 4 | How trials reach exactly 6000 values (cut, pad, resample) | `preprocessing.length_alignment` |
| 5 | SVM regularization and feature scaling, Kosch model | `kosch.svm_c`, `kosch.standardize` |
| 6 | KF state model, process noise, measurement noise | `kalman.state_model`, `kalman.process_noise`, `kalman.measurement_noise` |
| 7 | Whether the KF distance uses the prediction or the corrected state | `kalman.reference` |
| 8 | Whether the KF distance is smoothed before the statistics | `kalman.smooth_distance` |
| 9 | SVM regularization and feature scaling, KF model | `kalman.svm_c`, `kalman.standardize` |
| 10 | Segment length, knots, smoothing factor | `bspline.segment_s`, `bspline.n_interior_knots`, `bspline.smoothing_factor` |
| 11 | Fixed threshold of the plain B-spline model | `bspline.threshold` |
| 12 | Correlation ranges that select each threshold | `bspline.adaptive.correlation_ranges` |
| 13 | How segment decisions become one trial decision | `bspline.trial_aggregation` |
| 14 | Whether the slow baseline is reused in fast conditions | `evaluation.share_baseline_across_speeds` |
| 15 | Metric averaging (pooled or mean of folds) and statistical test | `evaluation.metric_aggregation`, `evaluation.significance_test` |
| 16 | Model, window, step, smoothing and vote length of the application | `realtime.*` |
| 17 | Whether and how the application calibrates gaze to the screen | `webcam.calibration` |
| 18 | Treatment of blinks and lost samples | `preprocessing.missing_samples` |
