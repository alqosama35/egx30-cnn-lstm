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

## Interpretation (important)
The rule passes, but the result is not evidence that the variant learned anything:
- Every variant run reached its best validation loss at **epoch 1** and early stopping restored those weights. The
  network effectively never trained beyond an initial state that outputs near-zero change.
- Its validation RMSE (278.5) is within 5% of validation persistence RMSE (266.4), and slightly worse. It is
  therefore a persistence forecast, not an improved model.
- The original model's lower error is, in turn, large relative to persistence. The variant's apparent improvement
  over the original reflects that the original fails to predict well, not that the variant predicts well.

## Decision
- The mechanical rule is satisfied, but the variant is a degenerate persistence predictor. It is **not adopted as an
  improvement**. Recommended status: "tried; collapses to persistence; not adopted".
- **No test pass has been run for the variant.** Running one would spend a further use of the EGX test set on a
  model with no validated skill over persistence. Any test pass requires the human to decide, and would be disclosed
  as a second test evaluation.

## Open items
- Paper-dataset check: not done. It would rerun the variant on DAX, DOW and S&P 500 (validation only, using the paper-dataset splits). Not recommended, because the variant collapsed to persistence on EGX validation.
- A non-degenerate variant (for example, a change target with a training fix such as a lower learning rate or a
  different early-stopping criterion) would be a new candidate and needs its own pre-registered rule before any run.
