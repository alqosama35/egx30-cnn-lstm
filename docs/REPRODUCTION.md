# Reproduction of Song & Choi (2023) on the paper's own indices

**Question:** does our implementation of the paper's CNN-LSTM reproduce the paper's reported performance on
the paper's own datasets, using the paper's scaling?

**Setup**
- Model: CNN-LSTM as in the paper's Table 1 (Conv1D 32, kernel 3, causal, ReLU; LSTM 128; BatchNorm; Dropout 0.2; Dense 1, ReLU).
- Training: Huber loss, Adam at 0.0005, batch 32, up to 50 epochs, early stopping with patience 10 on validation loss,
  no shuffling, 72% train / 8% validation / 20% test in time order.
- Scaling: the paper's, MinMax fitted on the whole series (so the test period is used in the scaling). Scaled-scale metrics, as in the paper.
- Data: DAX (GDAXI), Dow (DJI), S&P500 from FinanceDataReader, for the paper's periods. Files and manifest are in `data/paper/`.
- Seeds: three per cell (0, 1, 2). The paper reports single values without spread.
- Our numbers are test-set MSE and MAE on the scaled scale, mean ± standard deviation over the three seeds.
- Paper values: CNN-LSTM rows of Table 3 (one-step), read from the rendered page. Column "2000–2019" for DAX is the 24 Oct 2014 – 31 Dec 2019 period.
- Code: our own implementation only; the authors' code was not run.

## Full comparison (27 cells)

| Dataset | Window | Paper MSE | Our MSE (mean ± sd, 3 seeds) | Paper MAE | Our MAE (mean ± sd) |
|---|---|---|---|---|---|
| DAX 2014–19 | 5 | 0.0079 | 0.0040 ± 0.0008 | 0.0827 | 0.0543 ± 0.0086 |
| DOW 2000–19 | 5 | 0.0004 | 0.0061 ± 0.0027 | 0.0162 | 0.0725 ± 0.0196 |
| S&P500 2000–19 | 5 | 0.0040 | 0.0072 ± 0.0040 | 0.0600 | 0.0810 ± 0.0234 |
| DAX 2017–19 | 5 | 0.0539 | 0.0190 ± 0.0037 | 0.2120 | 0.1138 ± 0.0068 |
| DOW 2017–19 | 5 | 0.0154 | 0.0389 ± 0.0626 | 0.1188 | 0.1358 ± 0.1625 |
| S&P500 2017–19 | 5 | 0.1333 | 0.1060 ± 0.0233 | 0.3520 | 0.3141 ± 0.0351 |
| DAX 2019–21 | 5 | 0.0868 | 0.0367 ± 0.0379 | 0.2909 | 0.1739 ± 0.0939 |
| DOW 2019–21 | 5 | 0.0045 | 0.0829 ± 0.0929 | 0.0650 | 0.2454 ± 0.1824 |
| S&P500 2019–21 | 5 | 0.0032 | 0.0821 ± 0.1226 | 0.0544 | 0.2245 ± 0.2133 |
| DAX 2014–19 | 21 | 0.0078 | 0.0750 ± 0.1083 | 0.0742 | 0.2123 ± 0.2027 |
| DOW 2000–19 | 21 | 0.0159 | 0.0211 ± 0.0186 | 0.1178 | 0.1243 ± 0.0840 |
| S&P500 2000–19 | 21 | 0.0033 | 0.0262 ± 0.0183 | 0.0473 | 0.1477 ± 0.0694 |
| DAX 2017–19 | 21 | 0.0632 | 0.0225 ± 0.0006 | 0.2296 | 0.1228 ± 0.0003 |
| DOW 2017–19 | 21 | 0.0148 | 0.0566 ± 0.0513 | 0.1177 | 0.1973 ± 0.1418 |
| S&P500 2017–19 | 21 | 0.1074 | 0.0638 ± 0.0590 | 0.3223 | 0.2118 ± 0.1536 |
| DAX 2019–21 | 21 | 0.1507 | 0.0640 ± 0.0121 | 0.3865 | 0.2504 ± 0.0239 |
| DOW 2019–21 | 21 | 0.1950 | 0.0688 ± 0.0381 | 0.4398 | 0.2522 ± 0.0784 |
| S&P500 2019–21 | 21 | 0.2035 | 0.1357 ± 0.0452 | 0.4479 | 0.3611 ± 0.0653 |
| DAX 2014–19 | 42 | 0.0025 | 0.0216 ± 0.0163 | 0.0453 | 0.1213 ± 0.0696 |
| DOW 2000–19 | 42 | 0.0342 | 0.0313 ± 0.0145 | 0.1844 | 0.1700 ± 0.0433 |
| S&P500 2000–19 | 42 | 0.0210 | 0.0793 ± 0.0433 | 0.1428 | 0.2730 ± 0.0790 |
| DAX 2017–19 | 42 | 0.0496 | 0.0369 ± 0.0287 | 0.1883 | 0.1632 ± 0.0823 |
| DOW 2017–19 | 42 | 0.0783 | 0.0526 ± 0.0445 | 0.2781 | 0.1921 ± 0.1336 |
| S&P500 2017–19 | 42 | 0.0392 | 0.0452 ± 0.0382 | 0.1910 | 0.1740 ± 0.1271 |
| DAX 2019–21 | 42 | 0.0833 | 0.0442 ± 0.0175 | 0.2855 | 0.2053 ± 0.0419 |
| DOW 2019–21 | 42 | 0.0759 | 0.0924 ± 0.0359 | 0.2738 | 0.2984 ± 0.0583 |
| S&P500 2019–21 | 42 | 0.0004 | 0.1021 ± 0.0840 | 0.0152 | 0.2818 ± 0.1801 |

MSE: ours lower in 13/27 cells; MAE: ours lower in 14/27 cells
MSE ratio ours/paper: median 1.15, geometric mean 1.92
MAE ratio ours/paper: median 0.92, geometric mean 1.30
runs 81

## Summary

- **We do not reproduce the paper's values.** Ours are lower in 13 of 27 cells for MSE and in 14 of 27 for MAE, so the
  two are about equally often better or worse, but the size of the differences is not small.
- **Typical gap.** The median of our MSE over the paper's MSE is 1.15 (geometric mean 1.92); for MAE, the median ratio is
  0.92 (geometric mean 1.30). Median MAE is about 8% below the paper's, but MSE is typically larger, and by a lot in some cells.
- **Largest mismatches** are cells where the paper's MSE is near zero. The worst is S&P500 2019–21 at 42 days: paper MSE 0.0004
  (MAE 0.0152) against our 0.1021 (MAE 0.2818), about 255 times the paper's MSE. Other large ratios: S&P500 2019–21 at 5 days (26x),
  DOW 2019–21 at 5 days (18x), DOW 2000–19 at 5 days (15x). Our models do not reach that accuracy in those cells.
- **Seed spread is large.** In many cells the spread across seeds is as large as the mean, so single-seed comparisons
  with the paper would be unreliable. The paper reports no spread, so we cannot tell whether its values are typical.
- **Possible causes, not yet tested:** the exact look-back and feature details of the paper, its random seeds and
  training details that the paper does not state (the authors' code would show these, and reading it is permitted if disclosed),
  our early-stopping and validation split, and the training variance itself.

This document replaces the earlier 18-cell table (5 and 21 days only) that used to be in `docs/RESULTS.md`, which has been removed.
