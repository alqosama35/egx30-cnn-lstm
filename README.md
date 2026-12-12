# EGX 30 Forecasting with CNN-LSTM

Deep Learning course project (Capital University, Faculty of Computers & AI).

We re-implement the CNN-LSTM from Song and Choi (2023), apply it to the EGX 30
index, and compare it with the paper, a single-layer LSTM baseline, and the
persistence baseline (tomorrow's close = today's close).

## Summary and paper

- **Paper:** H. Song and H. Choi, "Forecasting Stock Market Indices Using the Recurrent Neural
  Network Based Hybrid Models: CNN-LSTM, GRU-CNN, and Ensemble Models," *Applied Sciences*,
  13(7), 4644, 2023. DOI: 10.3390/app13074644
- **New dataset:** EGX 30 daily data, 2014 to 2026 (`data/raw/EGX_30_Historical_Data.csv`)
- **Task:** predict the next trading day's close from the past *m* days (m in {5, 21, 42};
  m = 5 was selected on validation only)
- **Metrics:** MAE and RMSE (course requirement), plus MSE (the paper's metric)

**Headline result on the EGX 30 test set** (599 windows, 13 Nov 2023 - 4 May 2026;
mean ± sample std over seeds 0-4; price scale, EGX 30 points):

| Model | MAE | MSE | RMSE |
|---|---|---|---|
| Persistence (tomorrow = today) | 343.9 | 241,613 | 491.5 |
| CNN-LSTM (ours) | 4,802.9 ± 437.8 | 31,945,287 ± 5,002,428 | 5,639.0 ± 428.8 |
| LSTM baseline (ours) | 10,107.3 ± 9,918.8 | 202,852,312 ± 348,389,854 | 11,232.3 ± 9,790.8 |

**The EGX 30 CNN-LSTM does not beat the persistence baseline on the test set**
(RMSE 5,639.0 versus 491.5; MAE 4,802.9 versus 343.9). Neither does the LSTM
baseline. The test period lies far above the training price range, and the
train-only scaled inputs fall outside [0, 1], so the models extrapolate poorly.
The full analysis is in `docs/RESULTS.md`.

**Paper reproduction.** On the paper's own datasets (DAX, DOW, S&P 500; 9 datasets
× 3 windows × 3 seeds = 81 runs) our reproduction does **not** reproduce the
paper's values: ours is lower in **13 of 27 MSE cells and 14 of 27 MAE cells**;
the median MSE ratio (ours/paper) is 1.15 and the median MAE ratio is 0.92. The
full 27-cell table is in `docs/REPRODUCTION.md`.

**Bonus variant.** The next-day-change variant collapsed to persistence during
validation: its best validation loss was at epoch 1 for all three seeds, and its
mean validation RMSE was 278.5 versus 266.4 for validation persistence (the
original level model was 815.6 on the same seeds 0-2). The pre-registered
mechanical rule was satisfied, but the variant has no validated skill over
persistence, so it was **not adopted and no test pass was run**. See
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
- **Source:** Investing.com (per the project proposal). **Reuse terms are NOT yet
  confirmed** by the team, and the public URL is **to be confirmed**. See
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
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage val
```

**Test stage** (one evaluation per model, window and seed; requires
`--confirm-final`):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage test --confirm-final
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
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage val --epochs 2 --out-dir /tmp/claude-1000/readme_smoke
```

## Reproducing the tables

- **Validation summary:** every `--stage val` run appends a row to
  `results/summary_val.csv`.
- **Per-run test result:** every `--stage test` run writes
  `results/<model>_m<m>_s<seed>/test_final.json`.
- **Persistence reference:** the first test run in an output directory writes
  `results/persistence_test.json`.
- **Protocol runs:** seeds 0-4 for `cnn_lstm` and `baseline`, m = 5, validation
  and test, using the commands above (five validation runs and five test runs per
  model).
- **Paper reproduction:** fetch the data, then run each of the nine datasets with
  the paper's whole-series scaling. One cell looks like this:

  ```bash
  .venv/bin/python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage test --confirm-final --csv data/paper/dax_long.csv --scaler-scope all --out-dir results/paper/dax_long
  ```

  Repeat for the other eight keys in `data/paper/MANIFEST.json`, m in {5, 21, 42}
  and seeds 0-2. The existing 81 runs are in `results/paper/`.
- **Bonus validation:** the three delta runs are in `results/bonus/`; the
  validation table and decision are in `docs/BONUS.md`.

**Runtime.** Saved `run_info.json` files report the protocol m=5 CNN-LSTM runs at
15.6-23.2 s each on this CPU (the m=5 baseline at 7.4-16.0 s). All saved m=5
runs, including the paper reproduction and the bonus validation, took
6.1-23.2 s each. The slower windows took 8.5-39.6 s for m = 21 and 10.7-69.7 s
for m = 42. A budget of about 10-25 s per m = 5 run is realistic on CPU.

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

The Gradio app loads a saved run (`results/cnn_lstm_m5_s0` by default), takes the
last five days of Open, High, Low, Medium, Vol. and Change %, and shows the
predicted next close, the persistence value, and a plot. It never trains, never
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
10-25 s for m = 5) before using the demo or the plotting script
`scripts/plot_test_predictions.py`.

## Academic integrity

**The code in this repository was produced with an AI coding assistant: DeepSeek
v4.1 flash via OpenCode, orchestrated by Claude, under the team's instruction. It
is not team-written code.** The course guidelines (section 11) prohibit
AI-written code. Before submitting, the team must obtain and confirm the
instructor's permission **in writing**. If that permission is not granted, this
submission cannot be made as-is. Do not describe the code as team-written. Every
team member must read, run, and be able to explain every file.

## Status

**Done**

- Full pipeline: loading and cleaning, features, windows, chronological split,
  train-only scaling, CNN-LSTM and baseline LSTM, training with early stopping.
- Protocol runs on EGX 30: m = 5 selected on validation, five seeds, one test
  evaluation per seed; m = 21 and m = 42 also run.
- Paper reproduction on the paper's own indices: 81 runs and the 27-cell
  comparison.
- EGX scaling ablation under the paper's whole-series scaling.
- Architecture/hyperparameter material, actual-vs-predicted figures, bonus
  validation, and the Gradio demo code.
- Offline test suite (`pytest -q tests/`).

**Not done / not achieved**

- **The CNN-LSTM does not beat persistence on the EGX 30 test set.** Neither does
  the LSTM baseline.
- **We do not reproduce the paper's values** on the paper's own datasets (13 of
  27 MSE cells and 14 of 27 MAE cells are lower; the rest are higher).
- The bonus next-day-change variant collapsed to persistence and was **not
  adopted**; no test pass was run for it.
- The optional paper-dataset check for the bonus was not done.
- The EGX CSV's reuse terms and public URL are **not yet confirmed**.
- The instructor's written permission for AI-assisted code is **not yet
  confirmed**.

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
