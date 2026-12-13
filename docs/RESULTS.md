# Results (EGX 30, one-step-ahead close, protocol window m = 21)

> **Correction (2026-12-12):** an earlier version of the validation step scored early stopping against the unscaled price target. It was fixed in commit `01fd4a6`. All results below are from runs after the fix. Earlier numbers are superseded. The superseded results are no longer in the repository; they were included in commit f9c5b84 and are not part of the corrected results.

## Protocol window

The protocol window is **m = 21** for the CNN-LSTM and the LSTM baseline. It is the CNN-LSTM window with the lowest mean validation RMSE over seeds 0-4: 440.5 ± 79.6 (n = 5), from `docs/tables/validation_grid.md`. The test set did not choose it.

The bonus change-target variant uses **m = 5**, pre-registered and unchanged. That is a separate experiment, not the protocol window.

The earlier m = 5 test results were superseded and are not part of the corrected results. In particular, the corrected `results/cnn_lstm_m5_s*` folders contain validation artifacts only; they have no `test_final.json`, and the m = 5 original test runs are no longer in the repository, so they are not used.

## Validation grid (price scale)

Every value was read from the JSON files in `results/` by code available at git tag `full-version`; the full generated table is `docs/tables/validation_grid.md`. Cells are mean ± sample deviation (`ddof = 1`) over the seeds present (n = 5 for seeds 0-4), in EGX 30 points.

| Model | m | n | val RMSE (price) | val MAE (price) |
|---|---:|---:|---:|---:|
| cnn_lstm | 5 | 5 | 738.6 ± 272.1 | 573.1 ± 249.8 |
| cnn_lstm | 21 | 5 | 440.5 ± 79.6 | 347.4 ± 83.5 |
| cnn_lstm | 42 | 5 | 1,780.7 ± 2,384.6 | 1,536.5 ± 2,235.5 |
| baseline | 5 | 5 | 2,957.8 ± 5,038.9 | 2,785.4 ± 5,003.9 |
| baseline | 21 | 5 | 5,201.8 ± 6,350.2 | 5,035.4 ± 6,288.6 |
| baseline | 42 | 5 | 5,309.7 ± 6,464.7 | 5,132.5 ± 6,402.6 |

The protocol window is selected on validation only: it is the CNN-LSTM window with the lowest mean `val_RMSE_price` across seeds 0-4.

## Test set: price scale (primary)

Mean ± sample standard deviation (`ddof = 1`) over seeds, in EGX 30 points. The CNN-LSTM and baseline use the m = 21 protocol windows. Persistence is deterministic, and its windows are the same **m = 21** test windows; persistence error depends on the window, so compare it only with the m = 21 arms.

| Arm | MAE | MSE | RMSE |
|---|---:|---:|---:|
| Persistence (tomorrow = today), m = 21 | 344.7 | 242,622.1 | 492.6 |
| CNN-LSTM original, level target, m = 21 (seeds 0-4, n=5) | 1,078.1 ± 513.3 | 2,305,915.8 ± 1,999,463.5 | 1,403.8 ± 647.3 |
| LSTM baseline, m = 21 (seeds 0-4, n=5) | 13,442.0 ± 13,193.1 | 344,056,208.2 ± 442,230,903.3 | 14,264.5 ± 13,256.1 |

**The CNN-LSTM does not beat persistence on the m = 21 test windows** (RMSE 1,403.8 versus 492.6; MAE 1,078.1 versus 344.7). The baseline is far worse and unstable (RMSE 14,264.5 ± 13,256.1).

The original m = 5 seeds 0-2 test comparison is **not available** in the corrected results: the corrected `results/cnn_lstm_m5_s*` folders contain validation artifacts only. The superseded m = 5 test runs are no longer in the repository, so that row is dropped.

## Baseline instability

Some baseline seeds stop at epoch 1 with validation RMSE about 12,000-12,400. Two seeds (1 and 3) produce identical values at each window: 12,158.1 at m = 21 and 12,391.3 at m = 42 (from `results/summary_val.csv`). The likely cause is a collapsed output, but this is **not verified**.

## Test set: scaled scale (secondary)

> **Warning:** scaled-scale errors are **NOT comparable across different scalings**: the MinMax range itself differs, so a smaller scaled number can be a measurement artefact rather than a smaller price error. The bonus variant's scaled metrics apply the **level-price** scaler to the reconstructed price, as recorded in `docs/BONUS.md`.

| Arm | MAE | MSE | RMSE |
|---|---:|---:|---:|
| CNN-LSTM original, level target, m = 21 (seeds 0-4, n=5) | 0.0852 ± 0.0406 | 0.0144 ± 0.0125 | 0.1110 ± 0.0512 |
| LSTM baseline, m = 21 (seeds 0-4, n=5) | 1.0626 ± 1.0429 | 2.1501 ± 2.7636 | 1.1276 ± 1.0479 |
| CNN-LSTM bonus variant, change target, m = 5 (seeds 0-2, n=3) | 0.0300 ± 0.0002 | 0.0017 ± 0.0000 | 0.0411 ± 0.0002 |

Persistence is a price-only reference and has no scaled-scale metric, so it is omitted from this table.

## Reading these numbers

- Neither the CNN-LSTM nor the LSTM baseline beats the persistence baseline on the m = 21 test windows. The EGX 30 test period (16 Nov 2023 - 4 May 2026, 596 windows) lies far above the training range (prices roughly doubled), so the train-only scaled inputs fall outside [0, 1] and the models extrapolate poorly. This is the failure mode the proposal anticipated.
- The baseline is very unstable across seeds; the CNN-LSTM is more stable. The baseline's instability is consistent with the epoch-1 stops described above, but the cause is not verified.
- Validation RMSE for both models was much lower than test RMSE, which again reflects the level shift.
- These results were not tuned on the test set. Any change to fix the extrapolation problem (for example forecasting returns instead of price levels, which the proposal mentions) must be selected on validation and then re-run as a new, documented experiment.

## EGX 30: our scaling vs the paper's whole-series scaling (CNN-LSTM, test set)

Same model, data and seeds; only the scaler's fit scope differs. This is a second test evaluation under the paper's scaling, reported as an ablation. The corrected protocol test runs are present for m = 21; m = 5 and m = 42 train-only test runs are **not in the corrected results**, because those corrected run folders kept those windows for validation only. Mean ± sample std over seeds, price scale (EGX 30 points).

| Scaling | m | n | MAE (price) | RMSE (price) |
|---|---:|---:|---:|---:|
| Train-only scaling (protocol) | 5 | -- | -- | -- |
| Whole-series scaling (scope all) | 5 | 5 | 6,589.6 ± 10,278.6 | 7,301.6 ± 10,918.1 |
| Train-only scaling (protocol) | 21 | 5 | 1,078.1 ± 513.3 | 1,403.8 ± 647.3 |
| Whole-series scaling (scope all) | 21 | 5 | 3,123.0 ± 1,159.0 | 3,776.8 ± 1,126.9 |
| Train-only scaling (protocol) | 42 | -- | -- | -- |
| Whole-series scaling (scope all) | 42 | 5 | 5,406.5 ± 3,024.1 | 6,880.1 ± 4,175.4 |

Only the price scale is shown. The two scalings have different MinMax ranges, so their scaled-scale values are not comparable; the price scale is the fair comparison. The scope-all runs are the paper-style whole-series scaling, kept as an ablation and never mixed into the protocol table. At the protocol window, the paper-style scaling is worse on the price scale (RMSE 3,776.8 versus 1,403.8).

## Paper reproduction on the paper's own indices

The full 27-cell comparison (9 datasets x 3 windows, with the paper's and our values) is in `docs/REPRODUCTION.md` and `docs/tables/paper_repro.md`. The paper values are the CNN-LSTM one-step rows of Song & Choi (2023), Table 3, read from the rendered page; they are not invented. Our values are means over seeds 0-2 from the corrected runs, on the scaled scale (the paper's MinMax fitted on the whole series).

Our CNN-LSTM does **not** reproduce the paper's values:

- MSE: ours is lower in **17 of 27** cells.
- MAE: ours is lower in **20 of 27** cells.
- MSE ratio ours/paper: median **0.80**, geometric mean **0.97**.
- MAE ratio ours/paper: median **0.79**, geometric mean **0.85**.

Seed spread is large, and the paper reports no spread, so this is not a like-for-like claim about the method. The likely causes (exact look-back and feature details, random seeds, early stopping and validation split, training variance) are listed in `docs/REPRODUCTION.md`.

## Caveats on the paper comparison

- **Scaling choice.** The paper fits MinMax on each index's whole series, so its test values sit inside [0, 1]. We fit on training data only for the protocol, as the guidelines require. On EGX 30 this matters a lot: every test target lies above the highest training price. This is deviation D-05, recorded in the deviations log.
- **Different data and period.** EGX 30 with a 16 Nov 2023 - 4 May 2026 test window versus DAX, DOW and S&P500 with periods that share a range with their training data.
- **Single test period.** The paper's cells are three indices and three periods; ours is one index and one period, so it has no spread to compare against.
- **Feature detail.** The paper's Table 3 text says OHLV features, while its Table 4 shows MV performing best for CNN-LSTM; we used the paper's six inputs including Medium.

Under the train-only scaling, the EGX 30 result is far below the paper's, and the distribution shift explains much of the gap. A fair test of the method needs a decision from the team on the scaling rule, which is recorded as an open decision in the deviations log, not changed here.
