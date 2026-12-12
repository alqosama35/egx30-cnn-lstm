# Paper reproduction: paper Table 3 vs our corrected runs

The paper values are the CNN-LSTM one-step rows of Song & Choi (2023), Table 3, copied from `docs/REPRODUCTION.md` (they also appear in `/tmp/claude-1000/make_repro.py`); they are not invented. Our values are the mean over seeds 0-2 from the corrected runs in `results/paper/<key>/cnn_lstm_m<m>_s<seed>/test_final.json`, on the scaled scale (the paper's MinMax fitted on the whole series).

A ratio below one means ours is lower than the paper's. Each cell has three seeds; `n` is shown in the summary below.

Cells: 27 (9 datasets x 3 windows); runs: 81 (3 seeds per cell).

## MSE

| Dataset | m | Paper MSE | Our MSE (mean ± sd) | Ratio ours/paper | Flag |
|---|---:|---:|---:|---:|---|
| DAX 2014-19 | 5 | 0.0079 | 0.0009 ± 0.0003 | 0.11 | lower |
| DOW 2000-19 | 5 | 0.0004 | 0.0032 ± 0.0036 | 7.94 | higher |
| S&P500 2000-19 | 5 | 0.0040 | 0.0007 ± 0.0001 | 0.18 | lower |
| DAX 2017-19 | 5 | 0.0539 | 0.0643 ± 0.0040 | 1.19 | higher |
| DOW 2017-19 | 5 | 0.0154 | 0.0159 ± 0.0229 | 1.04 | higher |
| S&P500 2017-19 | 5 | 0.1333 | 0.1060 ± 0.0233 | 0.80 | lower |
| DAX 2019-21 | 5 | 0.0868 | 0.0275 ± 0.0458 | 0.32 | lower |
| DOW 2019-21 | 5 | 0.0045 | 0.0021 ± 0.0022 | 0.46 | lower |
| S&P500 2019-21 | 5 | 0.0032 | 0.0777 ± 0.1264 | 24.27 | higher |
| DAX 2014-19 | 21 | 0.0078 | 0.0068 ± 0.0064 | 0.87 | lower |
| DOW 2000-19 | 21 | 0.0159 | 0.0049 ± 0.0035 | 0.31 | lower |
| S&P500 2000-19 | 21 | 0.0033 | 0.0049 ± 0.0048 | 1.47 | higher |
| DAX 2017-19 | 21 | 0.0632 | 0.0503 ± 0.0090 | 0.80 | lower |
| DOW 2017-19 | 21 | 0.0148 | 0.0566 ± 0.0513 | 3.83 | higher |
| S&P500 2017-19 | 21 | 0.1074 | 0.0503 ± 0.0614 | 0.47 | lower |
| DAX 2019-21 | 21 | 0.1507 | 0.0640 ± 0.0121 | 0.42 | lower |
| DOW 2019-21 | 21 | 0.1950 | 0.0688 ± 0.0381 | 0.35 | lower |
| S&P500 2019-21 | 21 | 0.2035 | 0.1357 ± 0.0452 | 0.67 | lower |
| DAX 2014-19 | 42 | 0.0025 | 0.0078 ± 0.0095 | 3.13 | higher |
| DOW 2000-19 | 42 | 0.0342 | 0.0126 ± 0.0183 | 0.37 | lower |
| S&P500 2000-19 | 42 | 0.0210 | 0.0052 ± 0.0030 | 0.25 | lower |
| DAX 2017-19 | 42 | 0.0496 | 0.0459 ± 0.0082 | 0.93 | lower |
| DOW 2017-19 | 42 | 0.0783 | 0.0526 ± 0.0445 | 0.67 | lower |
| S&P500 2017-19 | 42 | 0.0392 | 0.0452 ± 0.0382 | 1.15 | higher |
| DAX 2019-21 | 42 | 0.0833 | 0.0442 ± 0.0175 | 0.53 | lower |
| DOW 2019-21 | 42 | 0.0759 | 0.0924 ± 0.0359 | 1.22 | higher |
| S&P500 2019-21 | 42 | 0.0004 | 0.0468 ± 0.0800 | 117.09 | higher |

## MAE

| Dataset | m | Paper MAE | Our MAE (mean ± sd) | Ratio ours/paper | Flag |
|---|---:|---:|---:|---:|---|
| DAX 2014-19 | 5 | 0.0827 | 0.0240 ± 0.0048 | 0.29 | lower |
| DOW 2000-19 | 5 | 0.0162 | 0.0406 ± 0.0308 | 2.50 | higher |
| S&P500 2000-19 | 5 | 0.0600 | 0.0214 ± 0.0016 | 0.36 | lower |
| DAX 2017-19 | 5 | 0.2120 | 0.2083 ± 0.0075 | 0.98 | lower |
| DOW 2017-19 | 5 | 0.1188 | 0.0944 ± 0.0914 | 0.79 | lower |
| S&P500 2017-19 | 5 | 0.3520 | 0.3141 ± 0.0351 | 0.89 | lower |
| DAX 2019-21 | 5 | 0.2909 | 0.1116 ± 0.1482 | 0.38 | lower |
| DOW 2019-21 | 5 | 0.0650 | 0.0369 ± 0.0251 | 0.57 | lower |
| S&P500 2019-21 | 5 | 0.0544 | 0.1992 ± 0.2342 | 3.66 | higher |
| DAX 2014-19 | 21 | 0.0742 | 0.0604 ± 0.0389 | 0.81 | lower |
| DOW 2000-19 | 21 | 0.1178 | 0.0554 ± 0.0240 | 0.47 | lower |
| S&P500 2000-19 | 21 | 0.0473 | 0.0527 ± 0.0262 | 1.11 | higher |
| DAX 2017-19 | 21 | 0.2296 | 0.1814 ± 0.0176 | 0.79 | lower |
| DOW 2017-19 | 21 | 0.1177 | 0.1973 ± 0.1418 | 1.68 | higher |
| S&P500 2017-19 | 21 | 0.3223 | 0.1769 ± 0.1461 | 0.55 | lower |
| DAX 2019-21 | 21 | 0.3865 | 0.2504 ± 0.0239 | 0.65 | lower |
| DOW 2019-21 | 21 | 0.4398 | 0.2522 ± 0.0784 | 0.57 | lower |
| S&P500 2019-21 | 21 | 0.4479 | 0.3611 ± 0.0653 | 0.81 | lower |
| DAX 2014-19 | 42 | 0.0453 | 0.0666 ± 0.0475 | 1.47 | higher |
| DOW 2000-19 | 42 | 0.1844 | 0.0753 ± 0.0739 | 0.41 | lower |
| S&P500 2000-19 | 42 | 0.1428 | 0.0597 ± 0.0157 | 0.42 | lower |
| DAX 2017-19 | 42 | 0.1883 | 0.1749 ± 0.0175 | 0.93 | lower |
| DOW 2017-19 | 42 | 0.2781 | 0.1921 ± 0.1336 | 0.69 | lower |
| S&P500 2017-19 | 42 | 0.1910 | 0.1740 ± 0.1271 | 0.91 | lower |
| DAX 2019-21 | 42 | 0.2855 | 0.2053 ± 0.0419 | 0.72 | lower |
| DOW 2019-21 | 42 | 0.2738 | 0.2984 ± 0.0583 | 1.09 | higher |
| S&P500 2019-21 | 42 | 0.0152 | 0.1364 ± 0.2022 | 8.98 | higher |

## Summary (computed by code)

- MSE: ours lower in **17 of 27** cells.
- MAE: ours lower in **20 of 27** cells.
- MSE ratio ours/paper: median **0.80**, geometric mean **0.97**.
- MAE ratio ours/paper: median **0.79**, geometric mean **0.85**.
