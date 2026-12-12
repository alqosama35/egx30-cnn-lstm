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
| **Paper mean (9 cells)** | | **0.0344** | **0.1391** |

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

## Paper reproduction on the paper's own indices (CNN-LSTM, paper's whole-series scaling)

Our code, the paper's datasets and periods, paper's scaling (fitted on the whole series, so the test
period is used in the scaling). Three seeds per cell; values are mean ± std over seeds, scaled scale.
Paper values are CNN-LSTM rows of Table 3 (one-step). The paper's DAX "2000–2019" column is the
24 Oct 2014 – 31 Dec 2019 period. 42-day paper rows are omitted (not legible in our reading).

| Dataset | Paper period | m | Paper MSE | Ours MSE | Paper MAE | Ours MAE |
|---|---|---|---|---|---|---|
| DAX | 2014–2019 | 5 | 0.0079 | 0.0040 ± 0.0008 | 0.0827 | 0.0543 ± 0.0086 |
| DAX | 2014–2019 | 21 | 0.0078 | 0.0750 ± 0.1083 | 0.0742 | 0.2123 ± 0.2027 |
| DOW | 2000–2019 | 5 | 0.0004 | 0.0061 ± 0.0027 | 0.0162 | 0.0725 ± 0.0196 |
| DOW | 2000–2019 | 21 | 0.0159 | 0.0211 ± 0.0186 | 0.1178 | 0.1243 ± 0.0840 |
| S&P500 | 2000–2019 | 5 | 0.0040 | 0.0072 ± 0.0040 | 0.0600 | 0.0810 ± 0.0234 |
| S&P500 | 2000–2019 | 21 | 0.0033 | 0.0262 ± 0.0183 | 0.0473 | 0.1477 ± 0.0694 |
| DAX | 2017–2019 | 5 | 0.0539 | 0.0190 ± 0.0037 | 0.2120 | 0.1138 ± 0.0068 |
| DAX | 2017–2019 | 21 | 0.0632 | 0.0225 ± 0.0006 | 0.2296 | 0.1228 ± 0.0003 |
| DOW | 2017–2019 | 5 | 0.0154 | 0.0389 ± 0.0626 | 0.1188 | 0.1358 ± 0.1625 |
| DOW | 2017–2019 | 21 | 0.0148 | 0.0566 ± 0.0513 | 0.1177 | 0.1973 ± 0.1418 |
| S&P500 | 2017–2019 | 5 | 0.1333 | 0.1060 ± 0.0233 | 0.3520 | 0.3141 ± 0.0351 |
| S&P500 | 2017–2019 | 21 | 0.1074 | 0.0638 ± 0.0590 | 0.3223 | 0.2118 ± 0.1536 |
| DAX | 2019–2021 | 5 | 0.0868 | 0.0367 ± 0.0379 | 0.2909 | 0.1739 ± 0.0939 |
| DAX | 2019–2021 | 21 | 0.1507 | 0.0640 ± 0.0121 | 0.3865 | 0.2504 ± 0.0239 |
| DOW | 2019–2021 | 5 | 0.0045 | 0.0829 ± 0.0929 | 0.0650 | 0.2454 ± 0.1824 |
| DOW | 2019–2021 | 21 | 0.1950 | 0.0688 ± 0.0381 | 0.4398 | 0.2522 ± 0.0784 |
| S&P500 | 2019–2021 | 5 | 0.0032 | 0.0821 ± 0.1226 | 0.0544 | 0.2245 ± 0.2133 |
| S&P500 | 2019–2021 | 21 | 0.2035 | 0.1357 ± 0.0452 | 0.4479 | 0.3611 ± 0.0653 |

Reading the table:
- We do not reproduce the paper's numbers. Across the 18 cells, our MSE is lower in 9 and higher in 9;
  our MAE is lower in 9 and higher in 9. Several cells are close, but the differences are mostly within
  seed noise.
- The seed spread is very large in many cells (std close to or above the mean, e.g. DOW and S&P500 2019–2021).
  A reproduction should show much tighter results; this instability is itself a finding and points to
  training variance (small data, one LSTM, Huber loss, no shuffling) rather than a clean replication.
- The paper reports single numbers without seed spread, so we cannot tell whether its values are typical
  or lucky.
- Because this uses the paper's whole-series scaling, it is the setting the paper used, not our course
  protocol. Any mismatch cannot be blamed on the scaling choice alone.
- Our reproduction is not yet a verified implementation. Confirming it would need the paper's exact
  look-back and its random seeds, and a look at its code (allowed for missing details, and to be disclosed).

## EGX 30: our scaling vs the paper's whole-series scaling (CNN-LSTM, test set)

Same model, data and seeds; only the scaler's fit scope differs. This is a second test evaluation under the
paper's scaling, reported as an ablation. The m=5 train-only runs are the protocol result; m=21 and m=42 were
run only with the paper's scaling. Mean ± std over seeds.

Price scale (EGX 30 points, directly comparable):

| Scaling | m | MAE | RMSE |
|---|---|---|---|
| Train-only (protocol) | 5 | 4,803 ± 438 | 5,639 ± 429 |
| Paper whole-series | 5 | 7,090 ± 10,951 | 7,712 ± 11,463 |
| Paper whole-series | 21 | 3,851 ± 2,089 | 4,639 ± 2,148 |
| Paper whole-series | 42 | 5,801 ± 2,505 | 6,659 ± 2,790 |

Scaled scale (NOT comparable across the two scalings, because the scale itself differs):

| Scaling | m | MSE | MAE |
|---|---|---|---|
| Train-only (protocol) | 5 | 0.200 ± 0.031 | 0.380 ± 0.035 |
| Paper whole-series | 5 | 0.075 ± 0.157 | 0.151 ± 0.233 |
| Paper whole-series | 21 | 0.011 ± 0.009 | 0.082 ± 0.045 |
| Paper whole-series | 42 | 0.023 ± 0.016 | 0.123 ± 0.053 |

Reading:
- The scaled-scale numbers look much better under the paper's scaling, but that is a measurement artefact:
  the paper's min and max span the whole series (about 5,700 to 52,700 points), so the same price error becomes
  a smaller number on the scaled scale. Do not present these as an improvement.
- On the price scale, which is the fair comparison, the paper's scaling at the protocol window (m=5) is
  worse on average (MAE 7,090 vs 4,803) and far less stable across seeds (std 10,951).
- The paper's scaling with m=21 has a lower average price error (MAE 3,851). That window was not selected
  on validation, and choosing it now because it scores best on the test set would be test-set selection. It is
  reported only as an observation for the team to discuss, not as a result.
- So the test-leakage explanation does not account for the gap in the way the earlier comparison suggested:
  removing it from the scaling did not improve the protocol window on the price scale.

## EGX 30 with the paper's scaling vs the paper's results (scaled scale, same scaling method)

Here the scaling method is the paper's, so the scaled-scale numbers are the fair comparison in form. The
paper reports one CNN-LSTM value per index and period; the reference below is the mean and range over the
paper's nine cells for each window. EGX 30 is one index, one period (2014–2026) and five seeds, so this is
a rough reference, not a like-for-like test. The EGX test period was also used in the paper-style scaling,
which the paper does too.

| Window | Paper mean MSE (range) | EGX paper-scaling MSE | Paper mean MAE (range) | EGX paper-scaling MAE |
|---|---|---|---|---|
| 5 days | 0.0344 (0.0004–0.1333) | 0.0745 ± 0.1569 | 0.1391 (0.0162–0.3520) | 0.1508 ± 0.2330 |
| 21 days | 0.0846 (0.0033–0.2035) | 0.0114 ± 0.0088 | 0.2426 (0.0473–0.4479) | 0.0819 ± 0.0445 |
| 42 days | 0.0427 (0.0004–0.0833) | 0.0229 ± 0.0156 | 0.1783 (0.0152–0.2855) | 0.1234 ± 0.0533 |

Reading:
- 5 days: EGX MSE is about 2x the paper's average, and MAE is about the same (1.08x). Its seed spread is
  very large (std about twice the mean MSE).
- 21 days: EGX MSE and MAE are below the paper's average (about 0.13x and 0.34x).
- 42 days: EGX MSE and MAE are below the paper's average (about 0.54x and 0.69x).
- The paper's own cells spread widely (for example 5-day MSE from 0.0004 to 0.1333), so an average across
  indices and periods does not tell us whether EGX 30 is "good" or "bad" for this model. Matching the paper
  would require the same index and period, which the reproduction on DAX, DOW and S&P500 already tested.
- Our own results are not stable across seeds at 5 days, and the 21- and 42-day averages rest on five seeds.
  Differences of this size should not be read as the model being better or worse than the paper.
