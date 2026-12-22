# Data

| Folder | Content | In git |
|---|---|---|
| `manifest.csv` | Path, size and SHA-1 of every dataset file | Yes |
| `raw/` | Original dataset files, never edited | No |
| `processed/` | Not used yet: preprocessing takes about a second, so nothing is stored | No |
| `samples/` | Small synthetic files for tests and demos | Yes |

## Getting the dataset

```bash
python3.13 -m src.main download    # about 850 MB on disk, takes a few minutes
python3.13 -m src.main validate    # checks every file, writes results/dataset_report.csv
```

The project uses the gaze recordings of Kosch et al. (CHI 2018), published under the MIT licence. Their
repository `github.com/tkosch/your-eyes-tell` returned 404 on 2026-12-22. Software Heritage archived it at
the author's last commit
([`4a786e1`](https://archive.softwareheritage.org/swh:1:rev:4a786e195b091b904d085ebc67b3d4263dd772b8)), and
`download` fetches that copy. Every file is checked against its SHA-1, and an interrupted download continues
where it stopped.

Do not commit participants' gaze recordings. Anything placed in `samples/` must be synthetic and named as
such, for example `synthetic_circle.csv`.

## Format

Established by inspecting all 420 recordings:

| Item | Content |
|---|---|
| `data/p1` to `p20` | 21 files per participant, named `<c, r or s>_<n-back>_<s or f>.txt`: circular, rectangular or sinusoidal target, n-back level 0 to 3, slow or fast |
| Rows | 6500 per file, 26 s at 250 Hz, no header, tab-separated |
| Columns 1, 22, 23 | Time in microseconds, left eye x and y in screen pixels |
| Columns 24, 25 | Right eye, identical to the left eye in every file |
| `data/groundtruth/*.csv` | Target x and y in pixels, one row per 4 ms |

## Quality

| Finding | Extent |
|---|---|
| Lost eyes, written as (0, 0) | 4.8% of samples in high, 1.9% in low workload trials |
| Eyes lost for more than 1 s at the end | 88 of 306 high, 1 of 51 low workload trials |
| Skipped samples, which shift all later rows against the target | More than 0.4 s in total in 122 of 357 trials, 41 s in the worst one |
| Recordings that end early and are padded with empty rows | 3 of 357 trials |
| Participant 9 | Two files use commas instead of tabs and have disordered timestamps, one recording is 73% empty |
| Participants 11 and 17 | Median distance to the target 405 and 220 px, others about 115 px |

The last two rows agree with the paper's reasons for excluding participants 9, 11 and 17. The first four are
not mentioned in either paper. [Results](../docs/results.md) shows what they do to the scores.
