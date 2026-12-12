# Test metrics (EGX 30, one-step-ahead, m = 21)

Every value is read from a saved JSON file by `scripts/make_test_table.py`; no number is typed in by hand. Rows with more than one seed report the mean ± the sample standard deviation (`ddof = 1`) across the seeds shown. Persistence is a single deterministic forecast: it comes from `results/persistence_test.json`, which was written by the first test run, and its windows are `m = 21` for the protocol.

The CNN-LSTM and LSTM-baseline protocol arms use `m = 21`. That window was chosen on validation: it has the lowest mean validation RMSE over seeds 0-4 for the CNN-LSTM (see `docs/tables/validation_grid.md`).

## Table A: price scale (primary)

Price-scale errors are in EGX 30 points and are directly comparable across arms.

| Arm | MAE | MSE | RMSE |
|---|---:|---:|---:|
| Persistence (tomorrow = today) | 344.7 | 242,622.1 | 492.6 |
| CNN-LSTM original, level target, m = 21 (seeds 0-4, n=5) | 1,078.1 ± 513.3 | 2,305,915.8 ± 1,999,463.5 | 1,403.8 ± 647.3 |
| LSTM baseline, m = 21 (seeds 0-4, n=5) | 13,442.0 ± 13,193.1 | 344,056,208.2 ± 442,230,903.3 | 14,264.5 ± 13,256.1 |
| CNN-LSTM bonus variant, change target, m = 5 (seeds 0-2, n=3) | 379.3 ± 2.4 | 270,561.7 ± 2,692.7 | 520.2 ± 2.6 |

The original seeds 0-2 comparison at m = 5 is **not available**: the corrected `results/cnn_lstm_m5_s*` folders contain validation artifacts only (no `test_final.json`). The superseded m = 5 test runs in `results_superseded_buggy/` are deliberately not used, so that row is dropped.

## Table B: scaled scale (secondary)

> **Warning:** scaled-scale errors are **NOT comparable across different scalings**: the MinMax range itself differs, so a smaller scaled number can be a measurement artefact rather than a smaller price error (see `docs/RESULTS.md`). The bonus variant's scaled metrics apply the **level-price** scaler to the reconstructed price, as recorded in `docs/BONUS.md`.

| Arm | MAE | MSE | RMSE |
|---|---:|---:|---:|
| CNN-LSTM original, level target, m = 21 (seeds 0-4, n=5) | 0.0852 ± 0.0406 | 0.0144 ± 0.0125 | 0.1110 ± 0.0512 |
| LSTM baseline, m = 21 (seeds 0-4, n=5) | 1.0626 ± 1.0429 | 2.1501 ± 2.7636 | 1.1276 ± 1.0479 |
| CNN-LSTM bonus variant, change target, m = 5 (seeds 0-2, n=3) | 0.0300 ± 0.0002 | 0.0017 ± 0.0000 | 0.0411 ± 0.0002 |

Persistence is a price-only reference and has no scaled-scale metric, so it is omitted from Table B.

## Training curves

`loss.png` (training and validation loss per epoch) is stored next to each run's other artifacts:

- CNN-LSTM protocol, seeds 0-4: `results/cnn_lstm_m21_s{0,1,2,3,4}/loss.png`
- LSTM baseline protocol, seeds 0-4: `results/baseline_m21_s{0,1,2,3,4}/loss.png`
- CNN-LSTM bonus variant, seeds 0-2: `results/bonus/cnn_lstm_delta_m5_s{0,1,2}/loss.png`
