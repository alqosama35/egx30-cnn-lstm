# Why the delta variant did not help (validation diagnostics)

Validation windows only: 240 windows per seed, the same split and train-only scaler as the saved runs. The script loads each `weights.keras` and `scaler.json`, rebuilds the validation windows, and reconstructs the price as `Price[t] + delta_hat`. No training was run and no test value was read or scored.

Definitions: the predicted and actual change are next-day price changes in price units. Correlation is Pearson's r. Sign agreement is the share of days where the two signs match. Reconstructed RMSE is on the price scale and should reproduce the recorded `val_metrics.json` value.

## Per-seed validation diagnosis

| Seed | Mean abs predicted change | Mean abs actual change | Std predicted change | Correlation | Sign agreement | Reconstructed RMSE | Recorded RMSE | Difference | Mean signed predicted change |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 43.86 | 197.55 | 12.07 | 0.023 | 42.5% | 277.90 | 277.90 | 0.000 | -43.86 |
| 1 | 47.01 | 197.55 | 11.25 | 0.021 | 42.5% | 278.98 | 278.98 | 0.000 | -47.01 |
| 2 | 45.75 | 197.55 | 11.99 | 0.018 | 42.5% | 278.59 | 278.59 | 0.000 | -45.75 |

The actual validation change is negative on 42.5% of days. A constant negative prediction would therefore score exactly 42.5% sign agreement.

RMSE check: the largest absolute difference from the recorded price RMSE is 0.000 (tolerance 0.5); all seeds match.

## Validation-loss trajectory (first 12 epochs; 11 available)

| Epoch | Seed 0 | Seed 1 | Seed 2 |
|---:|---:|---:|---:|
| 1 | 17,448.79 | 17,448.82 | 17,448.81 |
| 2 | 17,448.89 | 17,448.91 | 17,448.90 |
| 3 | 17,449.01 | 17,448.99 | 17,449.02 |
| 4 | 17,449.19 | 17,449.18 | 17,449.24 |
| 5 | 17,449.41 | 17,449.46 | 17,449.44 |
| 6 | 17,449.77 | 17,449.78 | 17,449.69 |
| 7 | 17,450.25 | 17,450.29 | 17,450.33 |
| 8 | 17,450.72 | 17,450.69 | 17,450.75 |
| 9 | 17,451.22 | 17,451.38 | 17,451.43 |
| 10 | 17,451.90 | 17,451.95 | 17,452.29 |
| 11 | 17,452.49 | 17,452.56 | 17,452.85 |

Epoch of the minimum val_loss (all 11 epochs): 1, 1, 1; recorded `best_epoch` in `history.json`: 1, 1, 1.

Mean validation close: 17,448.98. The epoch-1 val_loss is 17,448.79 for seed 0, the same order as the price level, not a change-scale loss. In the delta path `_prepare_train_val_data` returns `y_val` as the unscaled price level, and `main` passes it to `train_model`, so early stopping compares a scaled-change output with a price-level target. The loss rises after epoch 1, so the restored checkpoint is the first-epoch state.
