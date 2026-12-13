# EGX 30 Forecasting with CNN-LSTM

Deep Learning course project (Capital University, Faculty of Computers & AI).

We re-implement the CNN-LSTM from Song and Choi (2023), apply it to the EGX 30
index, and compare it with a single-layer LSTM baseline and with persistence
(tomorrow's close = today's close).

**Paper:** H. Song and H. Choi, "Forecasting Stock Market Indices Using the
Recurrent Neural Network Based Hybrid Models: CNN-LSTM, GRU-CNN, and Ensemble
Models," *Applied Sciences*, 13(7), 4644, 2023. DOI: 10.3390/app13074644

> **Correction (2026-12-12):** an earlier version of the validation step scored
> early stopping against the unscaled price target. It was fixed in commit
> `01fd4a6`. All results below are from runs after the fix. Earlier numbers are
> superseded and are not part of the corrected results.

## Dataset

`data/raw/EGX_30_Historical_Data.csv`: EGX 30 daily data, 3,001 rows,
2014-01-02 to 2026-05-05, SHA-256
`ebae40a59e2b12f8b77b28f3ace11bcafd2bee29a035857e42b62f18c852c57e`.

Source: https://github.com/markraouf10/EGX30-Analysis/blob/main/data/EGX_30_Historical_Data.csv
(the team's copy is byte-identical). The original data is from Investing.com.
That GitHub repository has **no licence file**, so reuse rights are **not
confirmed**; see `docs/REPORT.md` before redistributing the file.

The paper's own datasets are already in `data/paper/` (DAX, DOW, S&P 500).

## Install

Python 3.12, CPU only; pinned versions are in `requirements.txt`.

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest test_data.py -q
```

## Files

- `config.py` - every setting in one place (features, window `M`, split fractions, batch, epochs, learning rate, model sizes, CSV path).
- `data.py` - loads and cleans the CSV, builds features and windows, splits chronologically, fits the scalers.
- `model.py` - the CNN-LSTM and the LSTM baseline, compiled with Adam and Huber loss.
- `train.py` - trains one run and writes its artifacts.
- `summary.py` - prints mean +/- std of price MAE and RMSE per model and window.
- `plot.py` - draws actual vs predicted test prices from a saved run.
- `demo.py` - small Gradio app for one next-day forecast.
- `test_data.py` - three checks on the split, the window target and the scaler.
- `requirements.txt` - pinned environment.
- `data/` - input CSVs; `results/` - saved runs and metrics; `docs/` - reports, tables and figures.

## Commands

All commands run from the repository root. Validation trains and evaluates the
validation split only:

```bash
.venv/bin/python train.py --model cnn_lstm --m 21 --seed 0 --out tryout
```

`--test` evaluates the test split. The project rule is that the test set is used
**once**, after all choices are made on validation. The reported test results are
already in `results/`, and `--test` refuses to overwrite them. Do not use a new
`--out` folder to get around this, and do not tune settings on test results.

```bash
.venv/bin/python train.py --model cnn_lstm --m 21 --seed 0 --test
```

Bonus next-day-change variant (omit `--out` to write into `results/bonus/`):

```bash
.venv/bin/python train.py --model cnn_lstm --delta --m 5 --seed 0 --out tryout/bonus
```

Paper datasets with whole-series scaling (`--scale-all`; the paper does not state its scaling range). It also uses
test-period values in the scaler, so use it for the paper reproduction only:

```bash
.venv/bin/python train.py --model cnn_lstm --m 5 --seed 0 --csv data/paper/dax_long.csv --scale-all --test --out tryout/paper/dax_long
```

Summaries, plot and demo:

```bash
.venv/bin/python summary.py --split val
.venv/bin/python summary.py --split test
.venv/bin/python plot.py
.venv/bin/python demo.py
```

**IMPORTANT:** to try a different setting (LSTM units, learning rate, window,
...), edit `config.py` and add `--out tryout` to `train.py`. The recorded runs in
`results/` must not be overwritten.

`plot.py` and `demo.py` need saved weights (`weights.keras`), which are not in
git. Create them first with `train.py`; `plot.py` uses
`results/cnn_lstm_m21_s0` by default and `demo.py` uses the same weights.

## Results

Each run is written to `<out>/<model>_m<m>_s<seed>/` and contains
`weights.keras`, `history.json`, `loss.png`, and `val_metrics.json` or
`test_final.json`. A test run also writes `<out>/persistence_test.json` once.
Paper runs are in `results/paper/`; bonus runs in `results/bonus/`.

Test set, price scale (EGX 30 points), mean ± sample std over seeds:

| Model | MAE | MSE | RMSE |
|---|---|---|---|
| Persistence (tomorrow = today), m = 21 | 344.7 | 242,622.1 | 492.6 |
| CNN-LSTM original, level target, m = 21 (seeds 0-4) | 1,078.1 ± 513.3 | 2,305,915.8 ± 1,999,463.5 | 1,403.8 ± 647.3 |
| LSTM baseline, m = 21 (seeds 0-4) | 13,442.0 ± 13,193.1 | 344,056,208.2 ± 442,230,903.3 | 14,264.5 ± 13,256.1 |
| Persistence (tomorrow = today), m = 5 | 343.9 | 241,612.9 | 491.5 |
| CNN-LSTM original, level target, m = 5 (seeds 0-2) | 4,357.2 ± 611.7 | 25,610,549.8 ± 4,880,789.2 | 5,044.3 ± 497.9 |
| CNN-LSTM bonus variant, change target, m = 5 (seeds 0-2) | 379.3 ± 2.4 | 270,561.7 ± 2,692.7 | 520.2 ± 2.6 |

The CNN-LSTM does **not** beat persistence on the m = 21 test windows
(RMSE 1,403.8 versus 492.6). Persistence depends on the window, so compare it
only with runs on the same windows. The full analysis is in `docs/REPORT.md`;
the paper comparison is in `docs/tables/paper_repro.md`.

## Academic integrity

Every team member must read, run, and be able to explain every file in this
repository before submission.
