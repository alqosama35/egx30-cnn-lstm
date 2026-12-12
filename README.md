# EGX 30 Forecasting with CNN-LSTM

Deep Learning course project (Capital University, Faculty of Computers & AI).

We re-implement the CNN-LSTM from Song and Choi (2023), apply it to the EGX 30
index, and compare it with the paper, a single-layer LSTM baseline, and the
persistence baseline (tomorrow's close = today's close).

> **Correction (2026-12-12):** an earlier version of the validation step scored early stopping against the unscaled price target. It was fixed in commit `01fd4a6`. All results below are from runs after the fix. Earlier numbers are superseded. The superseded results are no longer in the repository; they were included in commit f9c5b84 and are not part of the corrected results.

## Summary and paper

- **Paper:** H. Song and H. Choi, "Forecasting Stock Market Indices Using the Recurrent Neural
  Network Based Hybrid Models: CNN-LSTM, GRU-CNN, and Ensemble Models," *Applied Sciences*,
  13(7), 4644, 2023. DOI: 10.3390/app13074644
- **New dataset:** EGX 30 daily data, 2014 to 2026 (`data/raw/EGX_30_Historical_Data.csv`)
- **Task:** predict the next trading day's close from the past *m* days (m in {5, 21, 42};
  m = 21 was selected on validation only; m = 5 is the pre-registered bonus window)
- **Metrics:** MAE and RMSE (course requirement), plus MSE (the paper's metric)

**Headline result on the EGX 30 test set** (m = 21 protocol windows; 596 windows, 16 Nov 2023 - 4 May 2026;
mean ± sample std over seeds 0-4; price scale, EGX 30 points):

| Model | MAE | MSE | RMSE |
|---|---|---|---|
| Persistence (tomorrow = today), m = 21 | 344.7 | 242,622.1 | 492.6 |
| CNN-LSTM original, level target, m = 21 (seeds 0-4) | 1,078.1 ± 513.3 | 2,305,915.8 ± 1,999,463.5 | 1,403.8 ± 647.3 |
| LSTM baseline, m = 21 (seeds 0-4) | 13,442.0 ± 13,193.1 | 344,056,208.2 ± 442,230,903.3 | 14,264.5 ± 13,256.1 |
| CNN-LSTM bonus variant, change target, m = 5 (seeds 0-2) | 379.3 ± 2.4 | 270,561.7 ± 2,692.7 | 520.2 ± 2.6 |

Persistence depends on the window, so compare it only with arms evaluated on the same windows. The m = 21
persistence row above is not the reference for the m = 5 bonus row; that comparison is in `docs/BONUS.md`.

**The EGX 30 CNN-LSTM does not beat the persistence baseline on the m = 21 test windows**
(RMSE 1,403.8 versus 492.6; MAE 1,078.1 versus 344.7). The LSTM baseline is far worse and
unstable (RMSE 14,264.5 ± 13,256.1); some baseline seeds stop at epoch 1 with
validation RMSE about 12,000-12,400. The test period lies far above the training
price range, and the train-only scaled inputs fall outside [0, 1], so the models
extrapolate poorly. The full analysis is in `docs/RESULTS.md`.

**Paper reproduction.** On the paper's own datasets (DAX, DOW, S&P 500; 9 datasets
× 3 windows × 3 seeds = 81 runs) our reproduction does **not** reproduce the
paper's values: ours is lower in **17 of 27 MSE cells and 20 of 27 MAE cells**;
the median MSE ratio (ours/paper) is 0.80 and the median MAE ratio is 0.79
(geometric means 0.97 and 0.85). The full 27-cell table is in
`docs/REPRODUCTION.md`.

**Bonus variant.** The next-day-change variant (m = 5, pre-registered) reached its
best validation loss at epoch 1 for all three seeds, and its mean validation RMSE
was 278.5 versus 266.4 for validation persistence. The pre-registered mechanical
rule was satisfied, but the variant has no validated skill over persistence. A
single disclosed test pass (seeds 0-2) gave a test RMSE of 520.2 versus 491.5 for
m = 5 persistence, so it **does not beat persistence and was not adopted**. The
corrected original m = 5 test runs are not part of the corrected results. See
`docs/BONUS.md`.

## Setup

Python 3.12 (tested with 3.12.3), CPU only; no GPU is required. The pinned
environment is in `requirements.txt`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests/
```

All commands below use `.venv/bin/python` so they work without activating the
environment. `pytest -q tests/` runs offline and does not train models, write to
`results/`, or use the network.

## Data

The EGX 30 file is `data/raw/EGX_30_Historical_Data.csv` (3,001 data rows,
2014-01-02 to 2026-05-05).

- **SHA-256:** `ebae40a59e2b12f8b77b28f3ace11bcafd2bee29a035857e42b62f18c852c57e`
- **Source:** https://github.com/markraouf10/EGX30-Analysis/blob/main/data/EGX_30_Historical_Data.csv
  (the team's copy is byte-identical: same SHA-256). The original data is from
  Investing.com (per the project proposal). That GitHub repository has **no
  licence file**, so reuse rights are **not confirmed**; see
  `docs/dataset_report.md` before redistributing the file.
- **Layout:** columns `Date, Price, Open, High, Low, Vol., Change %`; a UTF-8 BOM
  precedes the first header; dates are `MM/DD/YYYY`; file order is newest first;
  numbers are quoted text with thousands commas; volume ends in `M` and change
  ends in `%`. There are 9 missing `Vol.` values, forward-filled from the previous
  day (no backfill). `Price` is the closing value and is the target, not an input;
  the six inputs are Open, High, Low, Medium = (High + Low) / 2, Volume, Change %.
  See `docs/dataset_report.md` for the integrity checks and preprocessing decisions.

**Paper data.** The paper-reproduction data is downloaded with:

```bash
.venv/bin/python scripts/fetch_paper_indices.py
```

This command **needs network access** and was **not run here**. It downloads DAX
(GDAXI), DOW (DJI) and S&P 500 from FinanceDataReader, writes nine EGX-shaped CSVs
under `data/paper/`, and writes the manifest `data/paper/MANIFEST.json`. The nine
CSVs and manifest are already present in this repository.

## Running experiments

The runner is `src/run_experiment.py`; see `.venv/bin/python -m src.run_experiment --help`
for every option.

**Validation stage** (uses only the training and validation splits; the test
branch is dropped before scaling and evaluation):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 21 --seed 0 --stage val
```

**Test stage** (one evaluation per model, window and seed; requires
`--confirm-final`):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 21 --seed 0 --stage test --confirm-final
```

The single-test-evaluation rule is enforced by exit codes:

- **Exit code 2:** `--stage test` was requested without `--confirm-final`. The
  runner refuses before loading data.
- **Exit code 3:** a `test_final.json` already exists for this run (or a legacy
  global one exists under the output directory). The runner refuses to overwrite
  it. To re-evaluate, use a new `--out-dir` and disclose the extra test use.

Other options:

- `--scaler-scope {train,all}`: default `train` fits the scaler on the first 72%
  of rows only (deviation D-05). `all` reproduces the paper's whole-series MinMax
  and **uses test-period values in the scaling statistics**; it is for the
  disclosed ablation only, never for the protocol result.
- `--out-dir PATH`: artifact root. Default is `results/` (or `results/bonus/`
  for `--variant delta`).
- `--model {cnn_lstm,baseline}`, `--m {5,21,42}`, `--seed N`, `--csv PATH`.
- `--variant {level,delta}`: `level` is the original next-day-close target;
  `delta` is the bonus next-day-change variant (CNN-LSTM only).
- `--epochs N` and `--patience N`: smoke-test overrides only; omit them for a
  real run.

**Smoke test** (2 epochs, temporary output directory, never `results/`):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 21 --seed 0 --stage val --epochs 2 --out-dir /tmp/claude-1000/readme_smoke
```

## Reproducing the tables

- **Validation summary:** every `--stage val` run appends a row to
  `results/summary_val.csv`.
- **Per-run test result:** every `--stage test` run writes
  `results/<model>_m<m>_s<seed>/test_final.json`.
- **Persistence reference:** the first test run in an output directory writes
  `results/persistence_test.json`.
- **Protocol runs:** seeds 0-4 for `cnn_lstm` and `baseline`, m = 21, validation
  and test, using the commands above (five validation runs and five test runs per
  model). The corrected m = 5 and m = 42 folders for the original model are
  validation-only.
- **Paper reproduction:** fetch the data, then run each of the nine datasets with
  the paper's whole-series scaling. One cell looks like this:

  ```bash
  .venv/bin/python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage test --confirm-final --csv data/paper/dax_long.csv --scaler-scope all --out-dir results/paper/dax_long
  ```

  Repeat for the other eight keys in `data/paper/MANIFEST.json`, m in {5, 21, 42}
  and seeds 0-2. The existing 81 runs are in `results/paper/`.
- **Bonus validation:** the three delta runs are in `results/bonus/`; the
  validation table and decision are in `docs/BONUS.md`.

**Runtime.** Saved `run_info.json` files report the protocol m=21 CNN-LSTM test
runs at 26.2-30.8 s each on this CPU (the m=21 baseline at 11.7-40.1 s). The
m=5 validation runs took 15.3-22.9 s (CNN-LSTM) and 7.5-16.3 s (baseline). A
budget of about 25-40 s per m=21 run is realistic on CPU.

The written analyses are in `docs/RESULTS.md` (EGX numbers and scaling
ablations), `docs/REPRODUCTION.md` (27-cell paper comparison), `docs/BONUS.md`
(change variant), `docs/REPORT_MODEL.md` (architecture and paper-vs-ours
hyperparameters), and `docs/dataset_report.md` (data integrity).

Commands not executed while updating this README are marked **"not run here"**:
the full five-seed protocol, the paper reproduction, the network download, and
the demo. The only commands executed were `--help`, the 2-epoch validation smoke
run above, and `pytest -q tests/`.

## Demo

```bash
.venv/bin/python -m app.demo
```

The Gradio app loads a saved run (`results/cnn_lstm_m21_s0` by default), takes the
last 21 days of Open, High, Low, Medium, Vol. and Change %, and shows the
predicted next close, the persistence value, and a plot. The default saved run is
m = 21, matching the protocol result in this README. The app never trains, never
writes a file, and makes no external call once the packages are installed. It
shows the banner "Research demo, not trading advice; this model scores worse than
persistence on the EGX test period." This command was **not run here**.

## Output layout

```
results/<model>_m<m>_s<seed>/
  history.json        training history
  loss.png            training/validation loss curves
  run_info.json       versions, git commit, wall time, scaler scope, config
  scaler.json         train-only scaler bounds (scope and target mode recorded)
  val_metrics.json    validation metrics (val stage)
  test_final.json     test metrics (test stage only, once per run)
  weights.keras       best-validation weights (gitignored; regenerate, not in git)
results/summary_val.csv       one row per validation run
results/persistence_test.json persistence baseline for the test split
results/figures/              actual-vs-predicted figures from scripts/plot_test_predictions.py
results/bonus/                delta-variant validation runs and summary
results/paper/                paper-reproduction runs
```

`weights.keras` is ignored by `*.keras` in `.gitignore`, so a fresh clone has no
saved weights. Regenerate a run with the validation or test command above (about
25-40 s for m = 21) before using the demo or the plotting script
`scripts/plot_test_predictions.py`.

## Academic integrity

Every team member must read, run, and be able to explain every file in this
repository before submission.

## Status

**Done**

- Full pipeline: loading and cleaning, features, windows, chronological split,
  train-only scaling, CNN-LSTM and baseline LSTM, training with early stopping.
- Protocol runs on EGX 30: m = 21 selected on validation, five seeds, one test
  evaluation per seed. The corrected m = 5 and m = 42 originals are
  validation-only.
- Paper reproduction on the paper's own indices: 81 runs and the 27-cell
  comparison.
- EGX scaling ablation under the paper's whole-series scaling.
- Architecture/hyperparameter material, actual-vs-predicted figures, bonus
  validation, and the Gradio demo code.
- Offline test suite (`pytest -q tests/`).

**Not done / not achieved**

- **The CNN-LSTM does not beat persistence on the EGX 30 m = 21 test windows.**
  The LSTM baseline is far worse and unstable.
- **We do not reproduce the paper's values** on the paper's own datasets (17 of
  27 MSE cells and 20 of 27 MAE cells are lower; the rest are higher).
- The bonus next-day-change variant (m = 5) did not beat persistence and was **not
  adopted**. It was evaluated once on the test set (a disclosed second use of
  that period) and is also worse than m = 5 persistence there. The corrected
  original m = 5 test runs are not part of the corrected results.
- The optional paper-dataset check for the bonus was not done.
- The EGX CSV's reuse terms are **not yet confirmed** (the source repository
  has no licence).

## Repository layout

```
README.md                     this file
requirements.txt              pinned Python 3.12 CPU environment
data/raw/                     EGX 30 CSV, never modified
data/paper/                   paper-reproduction CSVs and MANIFEST.json
src/                          data pipeline, models, training, evaluation, runner
scripts/                      data fetch, report material, plots, bonus checks
app/                          Gradio demo (predict.py pure functions, demo.py UI)
tests/                        offline pytest suite
docs/                         results, reproduction, bonus, model, dataset, plans
results/                      metrics tables, loss curves, figures, saved runs
```
