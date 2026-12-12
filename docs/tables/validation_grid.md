# Validation grid (EGX 30, price scale)

Every value is read from `results/summary_val.csv` by `scripts/make_validation_table.py`; no number is typed in by hand. Cells are the mean ± sample standard deviation (`ddof = 1`) over the seeds present, `n = 5` for seeds 0-4. Errors are in EGX 30 points.

**Chosen protocol window (lowest mean validation RMSE for CNN-LSTM): m = 21** (mean val RMSE = 440.5, n = 5). The CNN-LSTM and LSTM baseline use this window.

## Corrected grid: CNN-LSTM and LSTM baseline

| Model | m | n | val RMSE (price) | val MAE (price) |
|---|---:|---:|---:|---:|
| cnn_lstm | 5 | 5 | 738.6 ± 272.1 | 573.1 ± 249.8 |
| cnn_lstm | 21 | 5 | 440.5 ± 79.6 | 347.4 ± 83.5 |
| cnn_lstm | 42 | 5 | 1,780.7 ± 2,384.6 | 1,536.5 ± 2,235.5 |
| baseline | 5 | 5 | 2,957.8 ± 5,038.9 | 2,785.4 ± 5,003.9 |
| baseline | 21 | 5 | 5,201.8 ± 6,350.2 | 5,035.4 ± 6,288.6 |
| baseline | 42 | 5 | 5,309.7 ± 6,464.7 | 5,132.5 ± 6,402.6 |

The protocol window is selected on validation only: it is the CNN-LSTM window with the lowest mean `val_RMSE_price` across seeds 0-4. The test set is not used for this choice.

## Bonus variant validation (m = 5, pre-registered)

The bonus change-target variant uses its own validation summary (`results/bonus/summary_val.csv`); it is shown separately and is not part of the protocol window selection.

| Model | m | n | val RMSE (price) | val MAE (price) |
|---|---:|---:|---:|---:|
| cnn_lstm_delta | 5 | 3 | 278.5 ± 0.5 | 207.0 ± 0.5 |
