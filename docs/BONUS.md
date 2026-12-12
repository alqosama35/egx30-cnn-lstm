# Bonus: next-day change variant of the CNN-LSTM (EGX 30, m=5)

## Change
One change only: the target is the next-day change `Price[t+1] - Price[t]` (scaled by the training change
standard deviation) with a linear output, instead of the next-day close with a ReLU output. Features, windows,
split, scaling (train-only), loss (Huber), optimizer, seeds and early stopping are unchanged.

Why: the original model's test-period predictions stay inside the training price range (see RESULTS.md,
saturation evidence), and persistence (tomorrow = today) beats it on the test set. Predicting changes removes
the need to extrapolate price levels.

## Validation (selection set only; seeds 0, 1, 2; m=5; price scale)

| Arm | Seed 0 RMSE | Seed 1 RMSE | Seed 2 RMSE | Mean RMSE | Mean MAE | Best epoch (per seed) |
|---|---|---|---|---|---|---|
| Original (level, ReLU) | 565.2 | 745.0 | 1136.8 | 815.6 | 666.4 | 23, 28, 20 |
| Variant (change, linear) | 277.9 | 279.0 | 278.6 | 278.5 | 207.0 | 1, 1, 1 |
| Persistence (validation only) | | | | 266.4 | 197.6 | n/a |

Source: `results/bonus/summary_val.csv`, `results/bonus/cnn_lstm_delta_m5_s*/val_metrics.json`,
`results/summary_val.csv` (original seeds 0–2), and `scripts/check_bonus_val.py`.

## Pre-registered decision rule (written before the validation runs)
Adopt the variant only if its mean validation RMSE is at least 5% lower than the original's AND it is lower on at
least 2 of 3 seeds. Mechanically, both conditions hold (278.5 vs 815.6; 3 of 3 seeds).

## Interpretation (validation)
The rule passes, but the result is not evidence that the variant learned anything:
- Every variant run reached its best validation loss at **epoch 1** and early stopping restored those weights. The
  network effectively never trained beyond an initial state that outputs near-zero change.
- Its validation RMSE (278.5) is within 5% of validation persistence RMSE (266.4), and slightly worse. It is
  therefore a persistence forecast, not an improved model.
- The original model's lower error is, in turn, large relative to persistence. The variant's apparent improvement
  over the original reflects that the original fails to predict well, not that the variant predicts well.

## Test pass (disclosed second use of the EGX test set)
The mechanical rule passed, so the variant was evaluated once on the test set, for seeds 0, 1 and 2, with
`--confirm-final` (one `test_final.json` per seed under `results/bonus/`). This is a second use of the EGX
test period: the original model had already been evaluated on it (RESULTS.md). Nothing was changed after seeing
these numbers. The original arm reuses its existing seed 0–2 test results (`results/cnn_lstm_m5_s{0,1,2}/test_final.json`).

| Model (price scale, EGX 30 test, 599 windows) | MAE | RMSE | Per-seed RMSE | Best epoch (per seed) |
|---|---|---|---|---|
| Persistence (tomorrow = today) | 343.9 | 491.5 | n/a | n/a |
| Original CNN-LSTM, level target (seeds 0–2) | 4,675.4 ± 199.0 | 5,470.4 ± 241.5 | 5,310.6, 5,748.2, 5,352.4 | 23, 28, 20 |
| Variant, change target (seeds 0–2) | 379.3 ± 2.4 | 520.2 ± 2.6 | 520.4, 517.4, 522.6 | 1, 1, 1 |

Mean ± sample standard deviation over three seeds. The variant's MAE and RMSE are both higher than persistence's
(by about 10% and 6%), so the variant does not beat the naive forecast on the test period either. It is still a
large improvement over the original level model, but that is a comparison against a model that fails badly, not
evidence of skill.

## Decision
- The validation rule was passed mechanically, but the validation result already showed the variant
  collapsed to persistence (epoch 1 for every seed, validation RMSE within 5% of validation persistence).
  The test pass confirms it: the variant is slightly worse than persistence on the test period.
- **Not adopted as an improvement.** Status: "tried; collapses to persistence; does not beat persistence on
  validation or test; not adopted".
- The bonus does not change the headline result: the EGX 30 CNN-LSTM does not beat persistence.

## Open items
- Paper-dataset check: not done. It would rerun the variant on DAX, DOW and S&P 500 (validation only, using the paper-dataset splits). Not recommended, because the variant collapsed to persistence on EGX validation.
- A non-degenerate variant (for example, a change target with a training fix such as a lower learning rate or a
  different early-stopping criterion) would be a new candidate and needs its own pre-registered rule before any run.
