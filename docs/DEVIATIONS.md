# Deviations log (requirement R52)

Every deliberate difference between this project and Song & Choi (2023) or the project proposal, with the reason and
the effect on the results. Facts are cited to the files that prove them; where a fact is not in those files it is
marked **not verified** rather than guessed.

Sources: `docs/REPORT_MODEL.md` (paper vs ours), `docs/dataset_report.md`,
`docs/RESULTS.md`, `docs/REPRODUCTION.md`, `docs/BONUS.md`, `README.md`, `docs/tables/split_counts.md`,
`docs/tables/validation_grid.md`.

Status values: **Decided** = choice fixed, effect understood; **Applied** = in the code/data/results; **Open** =
not settled. The protocol window is m = 21 for both the CNN-LSTM and the LSTM baseline.

## Data and preprocessing

| ID | Area | Paper or proposal | What we did | Why | Impact on results | Status (Decided / Applied / Open) |
|---|---|---|---|---|---|---|
| D-01 | Features | Paper: six inputs O, H, L, M = (H+L)/2, V, Ch; close is the target only (Sec. 3.2.2). The proposal wrongly listed close as an input. | Six paper features in `config.features`; `Price` (close) is used only as the next-day target; no feature ablation. | The paper settles the list (PLAN B5); the proposal's seven was wrong. | No reduction in comparability: input dimension 6 as in the paper. Feature-level differences remain possible but are not measured. | Applied |
| D-02 | Dataset | Paper: its own market data, DAX, DOW and S&P 500 (Sec. 3.2.1). | EGX 30 daily, 3,001 rows, 2014-01-02 to 2026-05-05, from the team's Investing.com-derived CSV. | The course task requires a new dataset. | Absolute errors are not comparable to the paper; only relative ordering is. Absolute EGX 30 errors are in EGX points. | Applied |
| D-03 | Volume gaps | Paper removes incomplete rows (Sec. 3.2.1). | The 9 missing `Vol.` values are forward-filled from the previous day; never backfilled. | Avoid dropping rows and keep the time order; no future information used. | 9 imputed volume values; window counts unchanged. The size of the effect on metrics is **not verified**. | Applied |
| D-04 | Price column | B6: `Price` = close was presumed, not confirmed. | `Price` is treated as the close after the B6 check: `Change %` equals the percentage change of `Price` within 0.005 percentage points for all rows (`docs/dataset_report.md`). | The check passed, so no transformation is needed. | Target is the closing price as in the paper; the target definition is not a deviation. | Applied |
| D-05 | Scaler fit scope | Paper: MinMax fitted on the "training part" (Sec. 3.2.1). | Protocol fits MinMax on the first 72% of rows only (scope `train`); validation/test are transformed with train statistics and never used in the fit. The paper's whole-series fit is run as the disclosed `--scaler-scope all` ablation. | Train-only scaling avoids leakage in the protocol; the whole-series ablation reproduces the paper's scaling for comparison. | Train-only: test inputs fall outside [0, 1] because the test period is above the training price range, so the models extrapolate. The scope-all ablation uses test-period values in the scaling statistics (test leakage) and is worse on the price scale at m = 21 (RMSE 3,776.8 vs 1,403.8); it is never mixed into the protocol table. The scaling-rule decision remains open for the team (`docs/RESULTS.md`). | Applied |

## Model, training and protocol

| ID | Area | Paper or proposal | What we did | Why | Impact on results | Status (Decided / Applied / Open) |
|---|---|---|---|---|---|---|
| D-06 | Framework | Paper: Keras 2.4.3 / TensorFlow 2.3.1 (Sec. 3.2.3). | Keras 3.16.0 / tensorflow-cpu 2.22.0; causal Conv1D via `padding="causal"`. | Pinned environment for reproducibility; TensorFlow has native causal padding, so fewer manual deviations. | Implementation-version differences could change exact weights and numbers. Whether they explain any part of the paper gap is **not verified**. | Applied |
| D-07 | Seeds and repeats | Paper likely reports a single run; it reports no spread. | Protocol reports mean ± sample standard deviation over seeds 0-4; the paper reproduction uses seeds 0-2. | Honest spread; fixed seeds and deterministic operations. | Every protocol number carries seed spread, which is large for the baseline. The paper's values have no spread to compare against. | Applied |
| D-08 | Look-back window | Paper: m in {5, 21, 42} (Sec. 3.2.2). | Candidate grid {5, 21, 42}; m = 21 chosen on validation only, as the CNN-LSTM window with the lowest mean validation RMSE (440.5 ± 79.6, n = 5). m = 5 is the pre-registered bonus window, not the protocol window. | Selection uses validation only; the test set does not choose it. | Protocol results are at m = 21 for both models. Corrected m = 5 and m = 42 original runs are validation-only. The bonus variant is reported at m = 5. | Applied |
| D-09 | Metric scale | Paper reports scaled-scale metrics (whole-series MinMax), as reproduced in `docs/REPRODUCTION.md`. | Price-scale metrics (primary) and scaled-scale metrics (secondary) are both reported; the paper comparison uses the scaled scale. | The course requires price-scale errors; the paper's table is scaled. | Scaled-scale errors are not comparable across different scalings (explicit warning in `docs/RESULTS.md`); the price scale is the fair comparison. | Applied |
| D-10 | Data volume | Paper size is unknown. | 3,001 raw rows; at m = 21 the split has 2,146 train, 238 validation and 596 test windows (`docs/tables/split_counts.md`). | The real train-window count, not an estimate; 2,146 samples for ~84k parameters gives overfitting risk, so early stopping (patience 10) is used. | Validation RMSE is much lower than test RMSE; seed spread is large; the baseline is unstable and some seeds stop at epoch 1. | Applied |
| D-11 | Layer order | Paper: Input → Conv1D → LSTM → BatchNorm → Dropout → Dense (Table 1; Sec. 3.1.1). | The same order in `src/models/cnn_lstm.py`. | The paper's order was confirmed from Table 1/Sec. 3.1.1. | No difference from the paper; 83,681 parameters at m = 5, F = 6 (`docs/REPORT_MODEL.md`). | Applied |
| D-12 | Baseline comparison | The proposal/plan asks for an apples-to-apples baseline row (PLAN Sec. 4.3). | The single-layer LSTM baseline uses the same m = 21 windows, split, loss and optimizer as the CNN-LSTM. | A like-for-like comparison; otherwise the window choice would confound the model comparison. | Baseline and persistence rows are on the same 596 m = 21 test windows as the CNN-LSTM, so their difference is not a window effect. | Applied |
| D-13 | Early stopping | An earlier implementation computed early-stopping validation loss against the unscaled price target. | Commit `01fd4a6` changed early stopping to validate on the scaled target. | Align the validation criterion with what the model is trained to predict. | All current results are from runs after the fix. The superseded results are no longer in the repository; they were included in commit f9c5b84 and are not part of the corrected results. The corrected m = 5 test rows are dropped. | Applied |
| D-16 | Hardware | The paper's hardware is not stated in the documents read here. | Runs use CPU TensorFlow (`tensorflow-cpu==2.22.0`), no GPU. | The environment is CPU-only. | Protocol m = 21 CNN-LSTM test runs take 26.2-30.8 s each (`README.md`). Any numerical difference between CPU and GPU is **not verified**. | Applied |

## Evaluation, bonus and reproduction

| ID | Area | Paper or proposal | What we did | Why | Impact on results | Status (Decided / Applied / Open) |
|---|---|---|---|---|---|---|
| D-14 | Test-set reuse | PLAN: test set evaluated once per model. | The EGX 30 test period was evaluated a second time for the bonus change-target variant (m = 5, seeds 0-2), disclosed in `docs/BONUS.md`; nothing was changed after seeing the numbers. | The pre-registered bonus decision rule passed on validation, so the one test pass was unavoidable to report the bonus honestly. | The EGX test period is no longer virgin. The bonus row is labelled as a second use; the protocol headline result is unchanged, and the variant does not beat m = 5 persistence. | Applied |
| D-15 | Paper reproduction data | Paper's own index data files. | DAX (GDAXI), DOW (DJI) and S&P 500 were downloaded with FinanceDataReader for the paper's periods; these are not the paper's exact data files. | The paper's exact files were not available; FinanceDataReader provides the same indices and periods. | Cells are not a bit-for-bit replay of the paper's inputs; part of any gap may come from data differences. How large that part is is **not verified**. | Applied |

## Rows not verified

- D-03: the metric effect of forward-filling the 9 volume gaps is not measured in the cited files.
- D-06: whether Keras/TensorFlow version differences contribute to the paper mismatch is not tested.
- D-15: how much of the 27-cell difference comes from the FinanceDataReader data rather than the method is not tested.
- D-16: whether CPU-only execution changes any reported number relative to a GPU run is not tested.
