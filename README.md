# Real-Time Cognitive Workload Estimation from Eye Movements

A Python implementation of the methods in
[*Your Eyes Under Pressure: Real-Time Estimation of Cognitive Load with Smooth Pursuit Tracking*](https://doi.org/10.3390/bdcc9110288)
(Dell'Acqua et al., 2025). When people follow a moving target with their eyes, mental effort makes the
movement less smooth. The paper classifies workload as low or high from that deviation.

> **Status: Phase 1, project skeleton.** Interfaces, configuration, documentation and tests exist. The
> algorithms are not implemented and there are no results yet.

## Models

| Name | Method | Needs the target position |
|---|---|---|
| `kosch` | Distance to the target, linear SVM (baseline from Kosch et al., 2018) | Yes |
| `kalman` | Distance to a Kalman filter prediction, linear SVM | No |
| `bspline` | Distance to a fitted B-spline, fixed threshold | No |
| `bspline_adaptive` | Same, with a threshold chosen from the movement's shape | No |

## Setup

Developed and tested with Python 3.13 on a MacBook Air M1 with 8 GB of memory. No GPU is needed.

```bash
git clone https://github.com/trkersenel/cognitive-workload-implementation.git
cd cognitive-workload-implementation
python3.13 -m pip install -r requirements.txt
```

No virtual environment is needed with Python from python.org. Homebrew's Python blocks global installs, so
use the python.org version or create an environment there.

## Usage

Run everything from the project folder:

```bash
python3.13 -m pytest            # tests
python3.13 -m src.main info     # models and parameters that still need a value
```

`python3.13 -m src.main evaluate` and `realtime` exist but stop with "Not implemented yet" until Phase 2.
Start the program with `-m src.main`; running `src/main.py` directly does not work.

## Documentation

- [Paper analysis](docs/paper_analysis.md): methods, inputs and outputs, open questions, threats to validity
- [Architecture](docs/architecture.md): data flow, modules, dependencies, structural changes
- [Roadmap](docs/roadmap.md): Phase 2 milestones and blockers
- [Data](data/README.md): where the dataset belongs

## Limits

- The dataset comes from a 250 Hz infrared eye tracker. Webcam gaze is slower and much less precise, so
  results on the dataset do not carry over to the webcam.
- This is a research project, not a medical or safety device.

## References

- P. Dell'Acqua, M. Garofalo, F. La Rosa, M. Villari. Your Eyes Under Pressure. *Big Data and Cognitive
  Computing* 9(11), 288, 2025. [doi:10.3390/bdcc9110288](https://doi.org/10.3390/bdcc9110288)
- T. Kosch, M. Hassib, P. Woźniak, D. Buschek, F. Alt. Your Eyes Tell. *CHI 2018*.
  [doi:10.1145/3173574.3174010](https://doi.org/10.1145/3173574.3174010)
