# Project Report: CNN-LSTM Re-implementation on EGX 30

Scope: requirements R27 (Report 1-7) and R28, R31, R32, R34, R35, R37, R39 and R52 by reference. Every number below is copied from the file named in the parenthesis after it; no number is from memory.

> **Correction (2026-12-12):** an earlier version of the validation step scored early stopping against the unscaled price target. It was fixed in commit `01fd4a6`. All results below are from runs after the fix. Earlier numbers are superseded. The superseded results are no longer in the repository; they were included in commit f9c5b84 and are not part of the corrected results. (README.md)

## 1. Report 1 - The paper

**Citation.** H. Song and H. Choi, "Forecasting Stock Market Indices Using the Recurrent Neural Network Based Hybrid Models: CNN-LSTM, GRU-CNN, and Ensemble Models," *Applied Sciences*, 13(7), 4644, 2023, DOI 10.3390/app13074644 (README.md).

**Task.** The paper predicts the next trading day's value from the past *m* days, with *m* in {5, 21, 42} (docs/DEVIATIONS.md, D-08). The target is the next-day close; close is not an input (docs/REPORT_MODEL.md).

**Dataset.** The paper evaluates its own market data for DAX, DOW and S&P 500, over nine dataset-period cells: DAX 2014-19, DOW 2000-19, S&P 500 2000-19, DAX 2017-19, DOW 2017-19, S&P 500 2017-19, DAX 2019-21, DOW 2019-21 and S&P 500 2019-21 (docs/REPRODUCTION.md). The comparison covers 27 cells (9 datasets x 3 windows) and 81 runs (3 seeds per cell) (docs/tables/paper_repro.md).

**Model.** The paper's CNN-LSTM is Input -> Conv1D (32 filters, kernel 3, stride 1, causal padding, ReLU) -> LSTM (128 units, tanh) -> BatchNormalization -> Dropout (0.2) -> Dense (1 unit, ReLU). Training uses Huber loss, Adam at learning rate 0.0005, batch size 32, at most 50 epochs, early-stopping patience 10, Glorot-Xavier weight initialization and no shuffling (docs/REPRODUCTION.md; docs/REPORT_MODEL.md).

**Results (paper Table 3).** The paper's CNN-LSTM one-step values are reproduced below from the paper's Table 3 as recorded in the reproduction file. The paper reports single values without spread (docs/REPRODUCTION.md).

| Dataset | m | Paper MSE | Paper MAE |
|---|---:|---:|---:|
| DAX 2014-19 | 5 | 0.0079 | 0.0827 |
| DOW 2000-19 | 5 | 0.0004 | 0.0162 |
| S&P 500 2000-19 | 5 | 0.0040 | 0.0600 |
| DAX 2017-19 | 5 | 0.0539 | 0.2120 |
| DOW 2017-19 | 5 | 0.0154 | 0.1188 |
| S&P 500 2017-19 | 5 | 0.1333 | 0.3520 |
| DAX 2019-21 | 5 | 0.0868 | 0.2909 |
| DOW 2019-21 | 5 | 0.0045 | 0.0650 |
| S&P 500 2019-21 | 5 | 0.0032 | 0.0544 |
| DAX 2014-19 | 21 | 0.0078 | 0.0742 |
| DOW 2000-19 | 21 | 0.0159 | 0.1178 |
| S&P 500 2000-19 | 21 | 0.0033 | 0.0473 |
| DAX 2017-19 | 21 | 0.0632 | 0.2296 |
| DOW 2017-19 | 21 | 0.0148 | 0.1177 |
| S&P 500 2017-19 | 21 | 0.1074 | 0.3223 |
| DAX 2019-21 | 21 | 0.1507 | 0.3865 |
| DOW 2019-21 | 21 | 0.1950 | 0.4398 |
| S&P 500 2019-21 | 21 | 0.2035 | 0.4479 |
| DAX 2014-19 | 42 | 0.0025 | 0.0453 |
| DOW 2000-19 | 42 | 0.0342 | 0.1844 |
| S&P 500 2000-19 | 42 | 0.0210 | 0.1428 |
| DAX 2017-19 | 42 | 0.0496 | 0.1883 |
| DOW 2017-19 | 42 | 0.0783 | 0.2781 |
| S&P 500 2017-19 | 42 | 0.0392 | 0.1910 |
| DAX 2019-21 | 42 | 0.0833 | 0.2855 |
| DOW 2019-21 | 42 | 0.0759 | 0.2738 |
| S&P 500 2019-21 | 42 | 0.0004 | 0.0152 |

Table source: docs/tables/paper_repro.md (values also recorded in docs/REPRODUCTION.md).

## 2. Report 2 - The new dataset

**Source.** The team copied `EGX_30_Historical_Data.csv` from https://github.com/markraouf10/EGX30-Analysis/blob/main/data/EGX_30_Historical_Data.csv (docs/dataset_report.md). The team's copy is byte-identical to that file, with SHA-256 `ebae40a59e2b12f8b77b28f3ace11bcafd2bee29a035857e42b62f18c852c57e` (README.md; docs/dataset_report.md). The original data is from Investing.com (docs/dataset_report.md). The source repository has no licence file, so reuse rights are **not confirmed** (README.md; docs/dataset_report.md).

**Size and period.** The file has 3,001 data rows and covers 2014-01-02 to 2026-05-05 (docs/dataset_report.md).

**Split counts (windows).** The split is chronological 72% / 8% / 20% for train / validation / test (docs/dataset_report.md). At m = 21 the counts are 2,146 train, 238 validation and 596 test windows; at m = 5 they are 2,157 / 240 / 599 (docs/tables/split_counts.md). At m = 21 the test windows run from 2023-11-16 to 2026-05-04; at m = 5 they run from 2023-11-13 to 2026-05-04 (docs/tables/split_counts.md).

## 3. Report 3 - Preprocessing

The preprocessing steps are copied from the dataset report; no step is added (docs/dataset_report.md).

1. Parse the Date with format `%m/%d/%Y`, sort ascending, keep the raw file untouched.
2. Strip commas, `%` and the `M` suffix; convert to float.
3. Volume: forward-fill the 9 missing values from the previous day (no backfill, so no future information); this is deviation D-03.
4. OHLC inconsistencies: keep as provided and report the count (the paper removes incomplete rows; there are none here, only the 93 inconsistent rows, which are not dropped because dropping them would break the time order of the windows).
5. Features (paper, Sec. 3.2.2): Open, High, Low, Medium = (High + Low) / 2, Volume, Change %. Target: next-day close (Price).

Source: docs/dataset_report.md.

For context, the file has 9 missing `Vol.` values and no other gaps; 93 rows violate the High/Low consistency with Open and Price, and there is one single-day Price repeat (docs/dataset_report.md).

## 4. Report 4 - Model and hyperparameters

**Block diagram.**

![CNN-LSTM block diagram](figures/cnn_lstm_block.png)

The diagram is generated from `build_cnn_lstm(5, 6, cfg)` at 150 dpi (docs/REPORT_MODEL.md). Shapes in the layer table are for m = 5 and F = 6; changing m changes only the first dimension of the Input and Conv1D outputs, not the parameter counts (docs/REPORT_MODEL.md).

**Layer table (m = 5, F = 6).**

| Layer | Output shape | Params | Trainable | Non-trainable |
|---|---|---:|---:|---:|
| Input | `(None, 5, 6)` | 0 | 0 | 0 |
| Conv1D | `(None, 5, 32)` | 608 | 608 | 0 |
| LSTM | `(None, 128)` | 82,432 | 82,432 | 0 |
| BatchNormalization | `(None, 128)` | 512 | 256 | 256 |
| Dropout | `(None, 128)` | 0 | 0 | 0 |
| Dense | `(None, 1)` | 129 | 129 | 0 |
| **Total** | | **83,681** | **83,425** | **256** |

Source: docs/REPORT_MODEL.md. The total is `model.count_params()` (docs/REPORT_MODEL.md).

**Paper versus ours.**

| Parameter | Paper | Ours | Same? |
|---|---|---|---|
| Dataset | DAX, DOW, S&P 500 | EGX 30 daily, 3,001 rows, 2014-01-02 to 2026-05-05 | No (D-02) |
| Input features | Six: Open, High, Low, Medium=(High+Low)/2, Volume, Change | Open, High, Low, Medium, Vol., Change % | Yes (D-01) |
| Target | Next-day close; close not an input | Price (= close) | Yes (D-04) |
| Look-back window m | {5, 21, 42} days | (5, 21, 42); **m = 21 selected on validation**, the protocol window; m = 5 is the pre-registered bonus window | Yes |
| Layer order | Input -> Conv1D -> LSTM -> BatchNorm -> Dropout -> Dense | Same | Yes (D-11) |
| Conv1D filters | 32 | 32 | Yes |
| Conv1D kernel size | 3 | 3 | Yes |
| Conv1D stride | 1 | 1 | Yes |
| Conv1D padding | causal | causal | Yes |
| Conv1D activation | ReLU | ReLU | Yes |
| LSTM units | 128 | 128 | Yes |
| LSTM activation | tanh | tanh | Yes |
| Batch normalization | Yes, after the LSTM | Yes, after the LSTM | Yes |
| Dropout rate | 0.2 | 0.2 | Yes |
| Dense units | 1 | 1 | Yes |
| Dense activation | ReLU | ReLU | Yes |
| Loss | Huber | huber | Yes |
| Optimizer | Adam | Adam | Yes |
| Learning rate | 0.0005 | 0.0005 | Yes |
| Batch size | 32 | 32 | Yes |
| Maximum epochs | 50 | 50 | Yes |
| Early-stopping patience | 10 | 10 | Yes |
| Weight initialization | Glorot-Xavier uniform, zero biases | Keras defaults: kernel glorot_uniform, bias zeros | Yes |
| Shuffling | No | No (shuffle=False) | Yes |
| Train/validation/test split | 80/20; last 10% of the first 80% is validation (72/8/20) | 72% / 8% / 20% by rows | Yes |
| Scaler fit scope | Training part | Train-only: first 72% of rows | No (D-05) |
| Missing volume values | Incomplete rows removed | 9 missing Vol. values forward-filled | No (D-03) |

Source: docs/REPORT_MODEL.md. Deviation IDs are defined in docs/DEVIATIONS.md.

**Protocol window correction.** The protocol window is m = 21, selected on validation as the CNN-LSTM window with the lowest mean validation RMSE over seeds 0-4 (440.5 ± 79.6, n = 5) (docs/RESULTS.md; docs/tables/validation_grid.md). m = 5 is the pre-registered bonus window, not the protocol window (docs/RESULTS.md).

## 5. Report 5 - Test table and training curves

**Test table (price scale, primary).** Values are mean ± sample standard deviation (`ddof = 1`) over the seeds shown, in EGX 30 points (docs/tables/test_table.md).

| Arm | MAE | MSE | RMSE |
|---|---:|---:|---:|
| Persistence (tomorrow = today), m = 21 | 344.7 | 242,622.1 | 492.6 |
| CNN-LSTM original, level target, m = 21 (seeds 0-4, n=5) | 1,078.1 ± 513.3 | 2,305,915.8 ± 1,999,463.5 | 1,403.8 ± 647.3 |
| LSTM baseline, m = 21 (seeds 0-4, n=5) | 13,442.0 ± 13,193.1 | 344,056,208.2 ± 442,230,903.3 | 14,264.5 ± 13,256.1 |
| CNN-LSTM bonus variant, change target, m = 5 (seeds 0-2, n=3) | 379.3 ± 2.4 | 270,561.7 ± 2,692.7 | 520.2 ± 2.6 |

Source: docs/tables/test_table.md.

**Window note.** Persistence depends on the window, so compare it only with arms evaluated on the same windows. The persistence row above uses the m = 21 test windows and is not the reference for the m = 5 bonus row (docs/tables/test_table.md; README.md). The original seeds 0-2 comparison at m = 5 is not available, because the corrected `results/cnn_lstm_m5_s*` folders contain validation artifacts only (docs/tables/test_table.md).

**Training curves.** `loss.png` stores the training and validation loss per epoch next to each run's other artifacts (docs/tables/test_table.md):

- `results/cnn_lstm_m21_s0/loss.png` through `results/cnn_lstm_m21_s4/loss.png` (docs/tables/test_table.md)
- `results/baseline_m21_s0/loss.png` through `results/baseline_m21_s4/loss.png` (docs/tables/test_table.md)
- `results/bonus/cnn_lstm_delta_m5_s0/loss.png` through `results/bonus/cnn_lstm_delta_m5_s2/loss.png` (docs/tables/test_table.md)

**Result.** The CNN-LSTM does **not** beat persistence on these m = 21 test windows: RMSE 1,403.8 versus 492.6 and MAE 1,078.1 versus 344.7 (docs/RESULTS.md; docs/tables/test_table.md). The LSTM baseline is far worse and unstable (RMSE 14,264.5 ± 13,256.1) (docs/RESULTS.md).

## 6. Report 6 - Discussion of differences from the paper (R32)

### (a) Reproduction on the paper's own indices

On the paper's own datasets and windows, the 27-cell comparison gives: ours is lower in **17 of 27** MSE cells and in **20 of 27** MAE cells; the MSE ratio ours/paper has median **0.80** and geometric mean **0.97**, and the MAE ratio has median **0.79** and geometric mean **0.85** (docs/tables/paper_repro.md; docs/REPRODUCTION.md).

This **does not reproduce the paper's values** (docs/REPRODUCTION.md). The size of the differences is not small, the paper reports no spread to compare against, and the seed spread is large (docs/REPRODUCTION.md). The largest mismatches are cells where the paper's MSE is near zero, for example S&P 500 2019-21 at m = 42, where the paper MSE is 0.0004 and the ours/paper ratio is 117.09 (docs/REPRODUCTION.md). These causes are listed as not verified: the exact look-back and feature details, random seeds, early stopping and validation split, and training variance (docs/REPRODUCTION.md).

### (b) The scaling effect

The protocol fits the scaler on the training part only; the paper's whole-series MinMax is run as a separate ablation (docs/RESULTS.md). At the protocol window m = 21, the train-only scaling gives MAE 1,078.1 ± 513.3 and RMSE 1,403.8 ± 647.3, while the whole-series scaling gives MAE 3,123.0 ± 1,159.0 and RMSE 3,776.8 ± 1,126.9 (docs/tables/egx_ablation.md; docs/RESULTS.md). On the price scale the paper-style scaling is worse at m = 21 (RMSE 3,776.8 versus 1,403.8) (docs/RESULTS.md).

### (c) Baseline instability

Some baseline seeds stop at epoch 1 with validation RMSE about 12,000-12,400; two seeds (1 and 3) produce identical values at each window, 12,158.1 at m = 21 and 12,391.3 at m = 42 (docs/RESULTS.md). The likely cause is a collapsed output, but this is **not verified** (docs/RESULTS.md).

### (d) The data differs from the paper's

The paper uses DAX, DOW and S&P 500; this study uses EGX 30 daily data (docs/DEVIATIONS.md, D-02). Absolute errors are therefore not comparable to the paper; only relative ordering is (docs/REPORT_MODEL.md; docs/DEVIATIONS.md).

### (e) Reasons that remain not verified

Reasons recorded as not verified stay not verified: the metric effect of forward-filling the 9 volume gaps (D-03), whether framework version differences contribute to the paper mismatch (D-06), how much of the 27-cell difference comes from the FinanceDataReader data rather than the method (D-15), and whether CPU-only execution changes any reported number relative to a GPU run (D-16) (docs/DEVIATIONS.md).

Deviation source: docs/DEVIATIONS.md.

## 7. Bonus (R34, R35, R37)

**What changed.** One change only: the target is the next-day change `Price[t+1] - Price[t]` (scaled by the training change standard deviation) with a linear output, instead of the next-day close with a ReLU output. Features, windows, split, scaling (train-only), loss (Huber), optimizer, seeds and early stopping are unchanged (docs/BONUS.md). The bonus uses m = 5, pre-registered before the runs and unchanged; it is not the protocol window (docs/BONUS.md).

**Validation (selection set only; seeds 0-2; m = 5; price scale).**

| Model | m | n | val RMSE (price) | val MAE (price) |
|---|---:|---:|---:|---:|
| cnn_lstm_delta (change, linear) | 5 | 3 | 278.5 ± 0.5 | 207.0 ± 0.5 |
| Persistence (validation only) | 5 | -- | 266.4 | 197.6 |

Sources: docs/tables/validation_grid.md (bonus part); docs/BONUS.md for the persistence row. Every variant run reached its best validation loss at epoch 1, and early stopping restored those weights (docs/BONUS.md). The corrected runs do not establish why the variant stops at epoch 1 (docs/BONUS.md).

**Test row (price scale, EGX 30 test, m = 5, 599 windows).**

| Model | MAE | MSE | RMSE |
|---|---:|---:|---:|
| Persistence (tomorrow = today), m = 5 | 343.9 | 241,613 | 491.5 |
| Variant, change target (seeds 0-2, n=3) | 379.3 ± 2.4 | 270,561.7 ± 2,692.7 | 520.2 ± 2.6 |

Source: docs/BONUS.md.

**Disclosure of the second test use.** The mechanical decision rule passed on validation, so the variant was evaluated once on the test set for seeds 0, 1 and 2 with `--confirm-final` (one `test_final.json` per seed under `results/bonus/`) (docs/BONUS.md). This is a second use of the EGX test period: the original model had already been evaluated on it, and nothing was changed after seeing these numbers (docs/BONUS.md; docs/DEVIATIONS.md, D-14).

**Decision.** The variant is **not adopted** (docs/BONUS.md). Its mean validation RMSE is 278.5, slightly worse than validation persistence 266.4, and its test RMSE is 520.2, worse than m = 5 persistence 491.5 (docs/BONUS.md). It therefore does not beat persistence on validation or test (docs/BONUS.md). This report does not claim that the variant helped and does not state a mechanism for the epoch-1 stop as established (docs/BONUS.md).

## 8. Demo app (R39)

The demo is `app/demo.py`, a Gradio UI (app/demo.py; README.md). Run it from the repository root with (README.md):

```bash
.venv/bin/python -m app.demo
```

The app loads a saved run (`results/cnn_lstm_m5_s0` by default), takes the last five days of Open, High, Low, Medium, Vol. and Change %, and shows the predicted next close, the persistence value, and a plot (README.md). The default saved run is m = 5, while the protocol result is m = 21 (README.md).

The honesty banner shown is: "Research demo, not trading advice; this model scores worse than persistence on the EGX test period." (README.md; app/demo.py).

The app loads saved weights and the stored scaler only; it never trains, never writes a file, and makes no external call once the packages are installed (README.md; app/demo.py). Sharing and telemetry are disabled (app/demo.py).

## 9. Deviations (R52)

The full deviations log is docs/DEVIATIONS.md. The IDs are D-01, D-02, D-03, D-04, D-05, D-06, D-07, D-08, D-09, D-10, D-11, D-12, D-13, D-14, D-15 and D-16 (docs/DEVIATIONS.md).

## 10. Limitations

- One dataset only: EGX 30 (docs/DEVIATIONS.md, D-02).
- One window selection: the protocol window m = 21 was chosen on validation (docs/RESULTS.md).
- Seeds 0-4 for the protocol and seeds 0-2 for the paper reproduction and the bonus (docs/DEVIATIONS.md, D-07; docs/BONUS.md).
- CPU only (docs/DEVIATIONS.md, D-16).
- The test period lies above the training range, so the train-only scaled inputs fall outside [0, 1] (docs/RESULTS.md).
- The test set was reused for the bonus (docs/DEVIATIONS.md, D-14).
- The early-stopping correction: all results are from runs after commit `01fd4a6` (README.md; docs/DEVIATIONS.md, D-13).

## 11. Team contributions (Report 7)

TO BE COMPLETED BY THE TEAM: one paragraph per member on what they did. Member names are left blank and no contributions are recorded here.

- Member ______: ______.
- Member ______: ______.
- Member ______: ______.
- Member ______: ______.
- Member ______: ______.
- Member ______: ______.

## 12. Reproduction

The commands below are copied from README.md.

**Setup** (README.md):

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest -q tests/
```

**Validation stage** (README.md):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 21 --seed 0 --stage val
```

**Test stage** (README.md):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 21 --seed 0 --stage test --confirm-final
```

**Paper reproduction data fetch** (README.md; needs network access and was not run here):

```bash
.venv/bin/python scripts/fetch_paper_indices.py
```

**One paper-reproduction cell** (README.md):

```bash
.venv/bin/python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage test --confirm-final --csv data/paper/dax_long.csv --scaler-scope all --out-dir results/paper/dax_long
```

**Demo** (README.md):

```bash
.venv/bin/python -m app.demo
```
