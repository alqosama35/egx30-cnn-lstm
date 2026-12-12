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

## Comparison with the paper (Song & Choi 2023, Table 3, CNN-LSTM, look-back 5, one-step)

Paper values read from the rendered Table 3 (page 12). Scaled-scale numbers (MinMax on each index's full series).

| Index | Period | Paper MSE | Paper MAE |
|---|---|---|---|
| DAX | 2000–2019 | 0.0079 | 0.0827 |
| DOW | 2000–2019 | 0.0004 | 0.0162 |
| S&P500 | 2000–2019 | 0.0040 | 0.0600 |
| DAX | 2017–2019 | 0.0539 | 0.2120 |
| DOW | 2017–2019 | 0.0154 | 0.1188 |
| S&P500 | 2017–2019 | 0.1333 | 0.3520 |
| DAX | 2019–2021 | 0.0868 | 0.2909 |
| DOW | 2019–2021 | 0.0045 | 0.0650 |
| S&P500 | 2019–2021 | 0.0032 | 0.0544 |
| **Paper mean (9 cells)** | | **0.0344** | **0.1213** |

| Our run (EGX 30, test, scaled scale) | MSE | MAE |
|---|---|---|
| CNN-LSTM, mean of 5 seeds | 0.200 ± 0.031 | 0.380 ± 0.035 |
| LSTM baseline, mean of 5 seeds | 1.268 ± 2.177 | 0.799 ± 0.784 |

Our CNN-LSTM is about 6x worse in MSE and 3x worse in MAE than the paper's average. The paper does not
report results for the baseline in this table; the LSTM benchmark rows are not used here.

### Why the gap is not a fair test of the method

- **Scaling choice.** The paper fits MinMax on each index's whole series, so its test values sit inside
  [0, 1]. We fit on training data only, as the guidelines require. On EGX 30 this matters a lot: every test
  target lies above the highest training price, and all test values of Open, High, Low and Medium are above
  the training maximum. The network's scaled outputs therefore saturate, which is the main reason our
  errors are large. This is a deviation (D-05), and it is measured, not assumed.
- **Different data and period.** EGX 30 with a 2025–2026 test window versus DAX, DOW and S&P500 with
  periods that share a range with their training data.
- **Single test period.** The paper's cells are three indices and three periods; ours is one index and one
  period, so it has no spread to compare against.
- **Feature detail.** The paper's Table 3 text says OHLV features, while its Table 4 shows MV performing best
  for CNN-LSTM; we used the paper's six inputs including Medium.

Conclusion: under our train-only scaling, the EGX 30 result is far below the paper's, and the
distribution shift explains much of the gap. A fair test of the method needs a decision from the team on
the scaling rule, which is recorded as an open decision in the deviations log, not changed here.
