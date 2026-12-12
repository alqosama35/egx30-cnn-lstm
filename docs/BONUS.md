# Bonus: next-day change variant of the CNN-LSTM (EGX 30, m=5)

> **Correction (2026-12-12):** an earlier version of the validation step scored early stopping against the unscaled price target. It was fixed in commit `01fd4a6`. All results below are from runs after the fix. Earlier numbers are superseded. The superseded results are no longer in the repository; they were included in commit f9c5b84 and are not part of the corrected results.

## Change
One change only: the target is the next-day change `Price[t+1] - Price[t]` (scaled by the training change
standard deviation) with a linear output, instead of the next-day close with a ReLU output. Features, windows,
split, scaling (train-only), loss (Huber), optimizer, seeds and early stopping are unchanged.

Why: the original model's test-period predictions stay inside the training price range (see RESULTS.md,
saturation evidence), and persistence (tomorrow = today) beats it on the test set. Predicting changes removes
the need to extrapolate price levels.

The bonus uses **m = 5**, which was pre-registered before these runs and is unchanged. It is not the protocol
window; the protocol window is m = 21 (see RESULTS.md).

## Validation (selection set only; seeds 0, 1, 2; m=5; price scale)

| Model | m | n | val RMSE (price) | val MAE (price) |
|---|---:|---:|---:|---:|
| cnn_lstm_delta (change, linear) | 5 | 3 | 278.5 ± 0.5 | 207.0 ± 0.5 |
| Persistence (validation only) | 5 | -- | 266.4 | 197.6 |

Source for the variant: `results/bonus/summary_val.csv` and `results/bonus/cnn_lstm_delta_m5_s*/val_metrics.json`;
the generated table is `docs/tables/validation_grid.md` (bonus part). Persistence is the naive validation-only
forecast on the same validation windows (computed from validation close prices).

## Pre-registered decision rule (written before the validation runs)
Adopt the variant only if its mean validation RMSE is at least 5% lower than the original's AND it is lower on at
least 2 of 3 seeds. Mechanically, both conditions hold (the variant's mean validation RMSE is more than 5% below
the original level model's, and lower on 3 of 3 seeds).

## Interpretation (validation)
- Every variant run reached its best validation loss at **epoch 1** and early stopping restored those weights
  (`best_epoch` = 1 on all three seeds).
- The variant's mean validation RMSE is 278.5, slightly worse than validation persistence RMSE 266.4. It is
  therefore not evidence of skill over the naive forecast.
- The original level model's validation error is much larger than persistence (m = 5: 738.6 ± 272.1, n = 5;
  see `docs/tables/validation_grid.md`). The variant's apparent improvement over the original reflects that the
  original fails to predict well, not that the variant predicts well.
- The corrected runs do not establish why the variant stops at epoch 1. An earlier explanation for the epoch-1
  stop came from the defective validation code and is **not valid** for these runs; it is no longer used.

## Test pass (disclosed second use of the EGX test set)
The mechanical rule passed, so the variant was evaluated once on the test set, for seeds 0, 1 and 2, with
`--confirm-final` (one `test_final.json` per seed under `results/bonus/`). This is a second use of the EGX
test period: the original model had already been evaluated on it. Nothing was changed after seeing these
numbers. The corrected original m = 5 test runs are not available (the corrected `results/cnn_lstm_m5_s*`
folders are validation-only, and the earlier m = 5 test runs were superseded), so no original-level m = 5 test
row is shown.

| Model (price scale, EGX 30 test, m=5, 599 windows) | MAE | MSE | RMSE | Per-seed RMSE | Best epoch (per seed) |
|---|---:|---:|---:|---|---|
| Persistence (tomorrow = today), m = 5 | 343.9 | 241,613 | 491.5 | n/a | n/a |
| Variant, change target (seeds 0-2, n=3) | 379.3 ± 2.4 | 270,561.7 ± 2,692.7 | 520.2 ± 2.6 | 520.4, 517.4, 522.6 | 1, 1, 1 |

Mean ± sample standard deviation over three seeds. Persistence for the m = 5 windows is available in
`results/bonus/persistence_test.json` (MAE 343.9, MSE 241,613, RMSE 491.5). The variant's MAE and RMSE are both
higher than m = 5 persistence, so the variant does not beat the naive forecast on the test period. It is still a
large improvement over the original level model, but that is a comparison against a model that fails badly, not
evidence of skill.

## Decision
- The validation rule was passed mechanically, but the variant's validation RMSE (278.5) is slightly worse than
  validation persistence (266.4) and its best epoch is 1 on every seed. The test pass does not reverse this: the
  variant is worse than m = 5 persistence on the test period.
- **Not adopted as an improvement.** Status: "tried; does not beat persistence on validation or test; not
  adopted".
- The bonus does not change the headline result: the EGX 30 CNN-LSTM does not beat persistence.

## Open items
- Paper-dataset check: not done. It would rerun the variant on DAX, DOW and S&P 500 (validation only, using the paper-dataset splits). Not recommended, because the variant did not beat persistence on EGX validation.
- A non-degenerate variant (for example, a change target with a training fix such as a lower learning rate or a
  different early-stopping criterion) would be a new candidate and needs its own pre-registered rule before any run.
