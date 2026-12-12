# Results (EGX 30, one-step-ahead close, window m = 5)

Window chosen on validation: mean validation RMSE (price scale) across 5 seeds
(CNN-LSTM 772, LSTM baseline 2,960; m=21 and m=42 were worse for both). Test set evaluated once per seed.

## Test set (mean ± sample std over seeds 0–4), price scale (EGX 30 points)

| Model | MAE | MSE | RMSE |
|---|---|---|---|
| Persistence (tomorrow = today) | 343.9 | 241,613 | 491.5 |
| CNN-LSTM (ours) | 4,802.9 ± 437.8 | 31,945,287 ± 5,002,428 | 5,639.0 ± 428.8 |
| LSTM baseline (ours) | 10,107.3 ± 9,918.8 | 202,852,312 ± 348,389,854 | 11,232.3 ± 9,790.8 |

Scaled scale (MinMax on training data), mean ± std:

| Model | MAE | MSE | RMSE |
|---|---|---|---|
| CNN-LSTM (ours) | 0.380 ± 0.035 | 0.200 ± 0.031 | 0.446 ± 0.034 |
| LSTM baseline (ours) | 0.799 ± 0.784 | 1.268 ± 2.177 | 0.888 ± 0.774 |

Paper (Song & Choi 2023, Table 3, one-step, look-back 5) is on other indices (DAX, DOW, S&P500) and a
different scale; it is not directly comparable and is listed in the report only as context.

## Reading these numbers

- Neither model beats the persistence baseline on this test set. The EGX 30 test period (2025–2026) lies
  far above the training range (prices roughly doubled), so the scaled inputs fall outside [0, 1] and the
  models extrapolate poorly. This is the failure mode the proposal anticipated.
- The baseline is very unstable across seeds (RMSE ranges widely); the CNN-LSTM is more stable.
- Validation RMSE for both models was much lower than test RMSE, which again reflects the level shift.
- These results were not tuned on the test set. Any change to fix the extrapolation problem (for example
  forecasting returns instead of price levels, which the proposal mentions) must be selected on validation
  and then re-run as a new, documented experiment.

Raw metrics: `results/<model>_m5_s<seed>/test_final.json`, validation summary: `results/summary_val.csv`,
persistence reference: `results/persistence_test.json`.
