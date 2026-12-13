# Project Report: CNN-LSTM Re-implementation on EGX 30

> **Correction (2026-12-12):** early stopping compared a scaled output with an unscaled price target. This was fixed in commit `01fd4a6`. All results below are from runs after the fix.

## 1. Paper

**Citation.** H. Song and H. Choi, "Forecasting Stock Market Indices Using the Recurrent Neural Network Based Hybrid Models: CNN-LSTM, GRU-CNN, and Ensemble Models," *Applied Sciences*, 13(7), 4644, 2023. DOI: 10.3390/app13074644.

**Task.** Predict the next trading day's close from the past *m* days, with *m* in {5, 21, 42}. Close is the target, not an input.

**Dataset.** The paper uses its own DAX, DOW and S&P 500 data over nine dataset-period cells.

**Model.** Input -> Conv1D (32 filters, kernel 3, causal, ReLU) -> LSTM (128 units, tanh) -> BatchNorm -> Dropout (0.2) -> Dense (1, ReLU). Huber loss, Adam at 0.0005, batch 32, up to 50 epochs, early-stopping patience 10, no shuffling.

**Results.** Paper Table 3, CNN-LSTM, m = 21:

| Dataset | MSE | MAE |
|---|---:|---:|
| DAX 2014-19 | 0.0078 | 0.0742 |
| DOW 2000-19 | 0.0159 | 0.1178 |
| S&P 500 2000-19 | 0.0033 | 0.0473 |

The paper reports single values without spread. See [tables/paper_repro.md](tables/paper_repro.md) for all 27 cells and three windows.

## 2. New dataset

- **Link:** https://github.com/markraouf10/EGX30-Analysis/blob/main/data/EGX_30_Historical_Data.csv
- **Checksum (SHA-256):** `ebae40a59e2b12f8b77b28f3ace11bcafd2bee29a035857e42b62f18c852c57e`
- **Rows:** 3,001 data rows.
- **Period:** 2014-01-02 to 2026-05-05.
- **Columns:** Date, Price, Open, High, Low, Vol., Change %.
- **Classes:** not applicable (forecasting).
- **Train/validation/test sizes:** at m = 21, 2,146 / 238 / 596 windows; at m = 5, 2,157 / 240 / 599.
- **Reuse rights:** not confirmed. The source repository has no licence file. The data originally comes from Investing.com.

## 3. Preprocessing

1. Parse the date as `%m/%d/%Y`, sort ascending, keep the raw file unchanged.
2. Strip commas, `%` and the `M` suffix, then convert to float.
3. Forward-fill the 9 missing `Vol.` values from the previous day; never backfill.
4. Keep the 93 rows with inconsistent High/Low values and report the count; dropping them would break time order.
5. Features: Open, High, Low, Medium = (High + Low) / 2, Volume, Change %. Target: next-day close.

## 4. Model and hyperparameters

![CNN-LSTM block diagram](figures/cnn_lstm_block.png)

Layer sizes for m = 5, F = 6: Input (5 x 6) -> Conv1D (5 x 32, 608 params) -> LSTM (128, 82,432 params) -> BatchNorm (128, 512 params) -> Dropout (128, 0 params) -> Dense (1, 129 params). Total 83,681 params (83,425 trainable, 256 non-trainable). Changing m changes only the first dimension of the Input and Conv1D outputs.

| Parameter | Paper | Ours |
|---|---|---|
| Dataset | DAX, DOW, S&P 500 | EGX 30 |
| Input features | Open, High, Low, Medium, Volume, Change | Same six |
| Target | Next-day close | Next-day close |
| Look-back m | {5, 21, 42} | {5, 21, 42}; m = 21 chosen on validation |
| Layer order | Conv1D -> LSTM -> BatchNorm -> Dropout -> Dense | Same |
| Conv1D | 32 filters, kernel 3, stride 1, causal, ReLU | Same |
| LSTM | 128 units, tanh | Same |
| BatchNorm / Dropout | After LSTM / 0.2 | Same |
| Dense | 1 unit, ReLU | Same |
| Loss / optimizer | Huber / Adam, lr 0.0005 | Same |
| Batch / epochs / patience | 32 / 50 / 10 | Same |
| Initialization / shuffling | Glorot-Xavier, no shuffle | Keras defaults, no shuffle |
| Split | 72 / 8 / 20 chronological | Same |
| Scaler fit | Not stated | Train-only, first 72% of rows |
| Missing volume | Remove incomplete rows | Forward-fill 9 values |

## 5. Test results

Our scaled values are mean ± sample standard deviation over seeds; paper values are single runs. Price values are in EGX 30 points.

| Arm | Scaled MSE | Scaled MAE | Price MAE | Price RMSE |
|---|---:|---:|---:|---:|
| Paper CNN-LSTM, DAX 2014-19, m = 21 | 0.0078 | 0.0742 | not reported | not reported |
| Paper CNN-LSTM, DOW 2000-19, m = 21 | 0.0159 | 0.1178 | not reported | not reported |
| Paper CNN-LSTM, S&P 500 2000-19, m = 21 | 0.0033 | 0.0473 | not reported | not reported |
| Our CNN-LSTM, m = 21 (seeds 0-4) | 0.0144 ± 0.0125 | 0.0852 ± 0.0406 | 1,078.1 ± 513.3 | 1,403.8 ± 647.3 |
| Our LSTM baseline, m = 21 (seeds 0-4) | 2.1501 ± 2.7636 | 1.0626 ± 1.0429 | 13,442.0 ± 13,193.1 | 14,264.5 ± 13,256.1 |
| Persistence, m = 21 | - | - | 344.7 | 492.6 |
| Our CNN-LSTM, original, m = 5 (seeds 0-2) | 0.1600 ± 0.0305 | 0.3444 ± 0.0484 | 4,357.2 ± 611.7 | 5,044.3 ± 497.9 |
| Persistence, m = 5 | - | - | 343.9 | 491.5 |
| Bonus variant, change target, m = 5 (seeds 0-2) | 0.0017 ± 0.0000 | 0.0300 ± 0.0002 | 379.3 ± 2.4 | 520.2 ± 2.6 |

The paper uses other data, and it does not state which rows its scaler is fitted on, so its scaled numbers are not directly comparable with ours. Persistence has no scaled metric.

**Window warning.** Compare rows only at the same window: m = 21 rows with each other, and m = 5 rows with each other.

![Actual vs predicted](figures/actual_vs_predicted.png)

Actual and predicted close for the CNN-LSTM at m = 21, seed 0, on the test period. This seed has a lower error (MAE 658.8) than the five-seed mean (1,078.1).

![CNN-LSTM training curves](figures/loss_cnn_lstm.png)

CNN-LSTM, m = 21, seed 0. Training loss falls from 0.062 to about 0.03. Validation loss is noisy, drops sharply near epoch 11, and reaches its minimum 0.00053 at epoch 18; it then rises with spikes. Early stopping restored epoch 18.

![Baseline training curves](figures/loss_baseline.png)

LSTM baseline, m = 21, seed 0. Training loss falls smoothly to near zero. Validation loss falls from 0.040 to its minimum 0.00088 at epoch 42 and then rises slightly to epoch 50.

![Bonus training curves](figures/loss_bonus.png)

Bonus variant, m = 5, seed 0. Training loss stays near 0.36. Validation loss rises from 1.07 at epoch 1 to 3.90 at epoch 11. The best epoch is 1, so early stopping restored the first epoch.

## 6. Discussion

**Paper reproduction.** On the paper's indices, scaling over the whole series (our reading of the paper, which does not state it), our values are lower in 17 of 27 MSE cells and 20 of 27 MAE cells. The MSE ratio ours/paper has median 0.80 and geometric mean 0.97; the MAE ratio has median 0.79 and geometric mean 0.85. We do not reproduce the paper's values. The largest mismatches are cells where the paper's MSE is near zero, for example S&P 500 2019-21 at m = 42: paper MSE 0.0004 versus ours 0.0468, a ratio of 117.09. The causes are not verified: the exact look-back and feature details, random seeds, early stopping and validation split, and training variance.

**Scaling effect.** At the protocol window m = 21, train-only scaling gives MAE 1,078.1 ± 513.3 and RMSE 1,403.8 ± 647.3. Whole-series scaling gives MAE 3,123.0 ± 1,159.0 and RMSE 3,776.8 ± 1,126.9. Whole-series scaling is worse on the price scale. The EGX 30 test period lies above the training range, so train-only scaled inputs fall outside [0, 1] and the models extrapolate.

**Baseline instability.** Some baseline seeds stop at epoch 1 with validation RMSE about 12,000-12,400. Seeds 1 and 3 produce identical values at each window: 12,158.1 at m = 21 and 12,391.3 at m = 42. The likely cause is a collapsed output, but this is not verified.

**Other differences.** The paper uses DAX, DOW and S&P 500; this study uses EGX 30, so absolute errors are not comparable. The metric effect of forward-filling the 9 volume gaps, the effect of framework versions, how much of the paper gap comes from the reproduction data, and any CPU-versus-GPU difference all remain not verified.

## 7. Bonus

One change only: the target is the next-day change `Price[t+1] - Price[t]`, scaled by the training change standard deviation, with a linear output, instead of the next-day close with a ReLU output. Features, windows, split, train-only scaling, loss, optimizer, seeds and early stopping are unchanged. The bonus uses m = 5, pre-registered before the runs.

**Validation (seeds 0-2, price scale).** The variant has validation RMSE 278.5 ± 0.5 and MAE 207.0 ± 0.5. Validation persistence has RMSE 266.4 and MAE 197.6. The decision rule was to adopt only if the variant's mean validation RMSE is at least 5% lower than the original's and lower on at least 2 of 3 seeds. The original m = 5 mean validation RMSE is 738.6 ± 272.1, so the rule passed mechanically: the variant is more than 5% lower and lower on 3 of 3 seeds. The variant is still slightly worse than persistence.

**Test (m = 5, 599 windows, seeds 0-2, price scale).**

| Model | MAE | RMSE |
|---|---:|---:|
| Original (price level, ReLU) | 4,357.2 ± 611.7 | 5,044.3 ± 497.9 |
| Variant (price change, linear) | 379.3 ± 2.4 | 520.2 ± 2.6 |
| Persistence | 343.9 | 491.5 |

The variant is far better than the original on the same data and split, but it does not beat persistence, so it is not adopted as the main model.

**Why it helped (likely explanation).** Test prices are above the training range. The original must predict a price level it never saw. The variant only predicts the change and adds it to today's price.

**Diagnosis.** On validation only, the correlation between predicted and actual change is about 0.02 (0.023, 0.021, 0.018). Sign agreement is 42.5%, the mean absolute predicted change is 43.9-47.0 against an actual 197.55, and the predicted change standard deviation is about 11-12. The change predictions are therefore small and close to persistence. The corrected runs do not establish why the best epoch is 1.

The test set was used again for the bonus: first for the variant, later for the original at m = 5 to complete the comparison. Nothing was changed after seeing either result.

**Demo app.** `demo.py` is a small Gradio app that loads the saved m = 21 seed-0 weights and shows the predicted next close from the last 21 rows; run it with `.venv/bin/python demo.py`. It is for illustration only, trains nothing and writes no files.

## 8. Team contributions

- Member ______: ______.
- Member ______: ______.
- Member ______: ______.
- Member ______: ______.
- Member ______: ______.
- Member ______: ______.

## 9. Limitations and reproduction

Limitations: one dataset (EGX 30); one protocol window (m = 21, chosen on validation); seeds 0-4 for the protocol and 0-2 for the paper reproduction and the bonus; CPU only; the test period lies above the training range, so train-only scaled inputs fall outside [0, 1]; the test set was used more than once (main results, bonus variant, original at m = 5). The volume-gap effect, framework-version effect, reproduction-data contribution and CPU-versus-GPU difference are not verified.

Setup, training and demo commands are in [README](../README.md). Validation trains on the validation split; `--test` evaluates the test split once. The recorded test results must not be overwritten.
