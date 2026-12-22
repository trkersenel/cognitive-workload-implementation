# Data

| Folder | Content | In git |
|---|---|---|
| `raw/` | Original dataset files, never edited | No |
| `processed/` | Output of `src/data/preprocessing.py` | No |
| `samples/` | Small files for tests and demos | Yes |

## Getting the dataset

The project uses the gaze recordings of Kosch et al. (CHI 2018). The reference paper points to
`https://github.com/tkosch/your-eyes-tell`, which returned 404 on 2026-12-22.

Once you have the files, put them in `data/raw/` unchanged. The loader is written against the real
format in Phase 2 (milestone M1).

Do not commit participants' gaze recordings. Anything placed in `samples/` must be synthetic and named
as such, for example `synthetic_circle.csv`.
