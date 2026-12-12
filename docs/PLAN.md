# PLAN: CNN-LSTM re-implementation on EGX 30 (Song & Choi 2023)

Paper: Song & Choi, Applied Sciences 13(7) 4644, DOI 10.3390/app13074644.
Task: predict next-trading-day value from the past m days, m in {5, 21, 42}.
Planning document only. No code is written here.

Assumption (header): course default is no AI-written code; the instructor has allowed it per the user's statement. Confirm in writing (email/LMS) and keep that message; state AI use in the report's contributions section.

Conventions: source in `src/`, tests in `tests/`, outputs in `results/`, raw data in `data/raw/`, derived in `data/processed/`. Role numbers: R1 leader, R2 model researcher, R3 data engineer, R4 CNN-LSTM implementer, R5 baseline/evaluation, R6 integration (repo/report/slides).

---------------------------------------------------------------------

## 1. Open blockers

| # | Blocker | Why it matters | Resolution | Owner |
|---|---------|----------------|------------|-------|
| B1 | Dataset CSV not on disk (`data/` has no file yet) | Nothing in WP02+ can be run | Download EGX 30 history, save as `data/raw/egx30.csv`, record source URL and download date in README | R3 |
| B2 | Python ML libs not installed (TensorFlow/Keras or PyTorch, numpy, pandas, scikit-learn, matplotlib) | Cannot train or test | Create venv, pick ONE framework (see D1), pin versions in `requirements.txt`, verify GPU on free tier | R6 (env), R1 (decision) |
| B3 | Paper numbers (MAE/RMSE/MSE for CNN-LSTM and baseline, per m) are unknown: TBD | Results table needs paper column | A team member reads paper tables from the PDF and fills Section 6 / results table "Paper" column. Mark `TBD` until then | R2 |
| B4 | RESOLVED from the paper (Song & Choi 2023, Sec. 3.2.2, Eq. 12–14, Table 1): inputs are 6 features O, H, L, M (=(H+L)/2), V, Ch over m days, m in {5, 21, 42}; target is next-day CLOSE only (close is not an input); 1-step output; Conv1D 32 filters k=3 stride 1 causal ReLU, LSTM 128 tanh, BatchNorm, Dropout 0.2, Dense(1) ReLU; Huber loss; Adam lr 0.0005; batch 32; max 50 epochs; early-stop patience 10; Glorot init; no shuffling | Closed | R2 |
| B5 | RESOLVED: the proposal's list of seven (open, high, low, close, volume, change, medium) is wrong because the paper uses six inputs and close is the target. Input = six features | Input dimension is 6 | Decision D-01 in Section 6 | R1 |
| B6 | Price = close is presumed, not confirmed | Target definition | Check: Price(t) vs Open(t+1) plausibility, High >= Price >= Low for all rows, Change % == Price(t)/Price(t-1)-1 to within rounding. Record result | R3 |
| B7 | Dates MM/DD/YYYY and row order unknown (source likely newest-first) | Wrong order silently leaks the future | Parse with explicit format, sort ascending, assert strictly increasing unique dates | R3 |

B5 resolution: make the feature list a config value (`FEATURES`). Default run uses the set the paper actually uses (from B4). If the paper cannot settle it, use the 7 columns (open, high, low, close, volume, change, medium) as primary because every one is derivable without leakage, and log this as a deviation (D-01) against the proposal's "6". Run the 6-feature set (no medium) as a labelled ablation on validation only. R1 decides and records the decision in Section 6 before WP04 is finalized. Do not silently pick.

Decisions needed from R1 before coding (record in `docs/DECISIONS.md` or Section 6):
- D1 Framework: Keras/TensorFlow (paper-style API, `padding="causal"` native) vs PyTorch (causal padding must be done manually: left-pad by kernel-1). Recommendation: Keras, fewer places to deviate.
- D2 Target: next-day close (raw price, inverse-transformed for metrics) vs scaled close. Metrics MUST be reported on the original price scale and, in addition, on the scaled scale for comparison with the paper (decide which one the paper uses, B4).
- D3 Scaler fit scope: fit on the training segment only (first 72% of rows = 80% x 90%), not on validation or test. Paper says "training part"; confirm it excludes validation.

---------------------------------------------------------------------

## 2. Phases and dependencies

| Phase | Content | Depends on | Exit criterion |
|-------|---------|------------|----------------|
| P0 Setup | Repo layout, venv, requirements, seeds policy, decisions D1-D3, blockers B1-B2 | none | `pytest` runs (even with zero tests); CSV present |
| P1 Paper facts | B3, B4, B5 | none (parallel with P0) | Hyperparameter table "Paper" column filled; feature set decided |
| P2 Data | WP02-WP05 (load, clean, features, windows, split, scaler) | P0 | Shapes verified; leakage tests pass |
| P3 Models | WP06, WP07 | P0, P1 | Both models build, forward pass shape correct, param counts logged |
| P4 Training and eval | WP08, WP09 | P2, P3 | One short smoke run on m=21 trains and saves metrics |
| P5 Experiments | WP10, WP11 (plots, runner), full runs m in {5,21,42} for CNN-LSTM and baseline, multiple seeds | P4 | All `results/` artifacts produced; each run <= ~2 h |
| P6 Test evaluation | Single test evaluation of chosen m (Section 4) | P5 | Test numbers written once to `results/test_final.json` |
| P7 Write-up | Report, slides, README, cover sheet, optional demo | P5 (draft), P6 (numbers) | Checklist in Section 5 all ticked |

Critical path: B1 -> WP02 -> WP04 -> WP08 -> WP11 -> P5 -> P6 -> report.
Parallelizable: WP06/WP07 (models) with WP02-WP05 (data); WP09/WP10 with WP08; report skeleton during P4.

---------------------------------------------------------------------

## 3. Work packages

Each is small enough for one delegated coding task. A package is done only when its tests pass. All paths are relative to repo root. Every package that touches randomness takes a seed argument; none calls global unseeded randomness.

### WP01 Config and hyperparameters (R1 owns, R2 reviews)
- Goal: one source of truth for every hyperparameter, so the paper-vs-ours table is generated from it.
- Input: values in this plan; paper values from B4.
- Output: `src/config.py` (frozen dataclass or dict: FEATURES, TARGET, WINDOW_CANDIDATES=[5,21,42], TRAIN_FRAC=0.8, VAL_FRAC_OF_TRAIN=0.1, BATCH=32, MAX_EPOCHS=50, PATIENCE=10, LR=0.0005, LOSS="huber", CONV_FILTERS=32, KERNEL=3, LSTM_UNITS=128, DROPOUT=0.2, SEEDS=[...], paths); `tests/test_config.py`.
- Acceptance: importing config has no side effects; values match paper/proposal list; `to_table()` returns rows (name, paper value, our value) with paper TBD where unknown; test asserts split fractions and that seeds list is non-empty and fixed.

### WP02 Data loading and cleaning (R3)
- Goal: read raw CSV to a clean, ascending, numeric DataFrame.
- Input: `data/raw/egx30.csv`.
- Output: `src/data/load.py` (`load_raw(path)`, `clean(df)`); `tests/test_load.py`; `data/processed/egx30_clean.csv` (written by runner, not committed if large).
- Behaviour: parse Date with `%m/%d/%Y`; strip commas, cast Price/Open/High/Low to float; Vol. suffix K/M/B to numbers; Change % strip "%" to float; sort ascending; assert unique strictly increasing dates; handle the 9 missing Vol. by forward-fill only (never backfill, never use future rows) and log their dates; also add a policy for a missing value at row 0 (drop that row). Check High >= max(Open, Price, Low) and Low <= min(...) and report violations (B6/B7).
- Acceptance: row count 3,000 (or documented difference); zero NaN after clean; tests on a tiny fixture CSV cover comma numbers, "496.94M", "1.2K", "-0.35%", descending input becoming ascending, missing volume forward-filled, duplicate date raising error.

### WP03 Feature building (R3)
- Goal: build the model feature matrix and the target.
- Input: clean DataFrame; `config.FEATURES`.
- Output: `src/data/features.py` (`build_features(df, features)` returns feature array, target array, dates); `tests/test_features.py`.
- Behaviour: medium = (High+Low)/2 computed row-wise only; Change % kept as given or recomputed (decide in B6, state in report); target at row t = close at t+1. No rolling stats that peek forward.
- Acceptance: column order equals config; shapes (N, F); target shifted by exactly one row, last row dropped; test shows medium value on a hand-computed row and that changing row t+1 never changes features at row t.

### WP04 Windowing and time split (R3)
- Goal: supervised samples and chronological split without leakage.
- Input: feature array, target array, m.
- Output: `src/data/windows.py` (`make_windows(X, y, m)` -> (n, m, F), (n,); `time_split(...)`); `tests/test_windows.py`.
- Behaviour: split by sample position: first 80% train+val region, last 20% test; inside the first region, the last 10% is validation. No shuffling. Target index decides which split a sample belongs to; a window's inputs may reach back into the earlier split (that is legitimate history), but no window uses data later than its target day. Record split boundary dates. Samples dropped for short history (first m-1 rows) are documented.
- Acceptance: for m in {5,21,42}: counts add up; max index/date in train < val < test; no overlap; order preserved; window k equals rows k..k+m-1 and target equals close at k+m; fractions within one sample of 72/8/20.

### WP05 Scaler (R3)
- Goal: MinMax scaling fitted on training only, with inverse for target.
- Input: train/val/test arrays.
- Output: `src/data/scaling.py` (`fit_scaler(train_rows)`, `transform`, `inverse_target`); `tests/test_scaling.py`.
- Behaviour: fit on training segment rows only (D3); apply to val/test (values may fall outside [0,1], do not clip, note in report); separate handling or a stored close-column min/max so predictions can be inverted to price units; persist scaler params to `results/<run>/scaler.json`.
- Acceptance: train min=0, max=1 per feature; val/test transform uses train stats (test with a test value above train max giving >1); inverse(transform(x)) == x within 1e-9; asserts fit is never called with val/test rows.

### WP06 CNN-LSTM model (R4, spec by R2)
- Goal: build the paper architecture.
- Input: m, n_features from config.
- Output: `src/models/cnn_lstm.py` (`build_cnn_lstm(m, n_features, cfg)`); `tests/test_cnn_lstm.py`.
- Architecture: Input(m, F) -> Conv1D(32, k=3, causal, ReLU) -> LSTM(128) -> BatchNorm -> Dropout(0.2) -> Dense(1). Compile with Adam lr 0.0005, Huber loss. Layer order follows the paper; if the paper's order differs (B4), follow the paper and log it.
- Acceptance: output shape (batch, 1) for m in {5,21,42}; layer config matches the table (filters 32, kernel 3, padding "causal", units 128, rate 0.2); parameter count printed and saved; causal check: perturbing the last time step does not change Conv1D outputs at earlier steps; seed gives identical initial weights.

### WP07 Baseline LSTM (R5)
- Goal: LSTM(128) + Dense(1), same split, windows, loss, optimizer.
- Input: same as WP06.
- Output: `src/models/baseline_lstm.py` (`build_baseline(m, n_features, cfg)`); `tests/test_baseline.py`.
- Acceptance: output shape (batch,1); exactly one recurrent layer, 128 units, no Conv/BatchNorm/Dropout; same compile settings as WP06 (asserted by comparing optimizer lr and loss name).

### WP08 Training loop with seeds and early stopping (R4 with R5 review)
- Goal: deterministic, resumable training function shared by both models.
- Input: model, train/val arrays, config, seed.
- Output: `src/train.py` (`set_seed(seed)`, `train(model, Xtr, ytr, Xval, yval, cfg, seed, out_dir)`); `tests/test_train.py`.
- Behaviour: set python, numpy, framework seeds and the framework's deterministic-ops flag; batch 32, shuffle=False within time order is NOT required for the batch iteration of training samples but keep the split chronological (state in report whether batches are shuffled; default: no shuffle, matching "no shuffle"); up to 50 epochs; EarlyStopping on val loss, patience 10, restore best weights; save history (`history.json`), best weights, epoch count, wall time. No test data accepted by this function (signature enforces it).
- Acceptance: two runs with same seed on a tiny synthetic set give identical history to tolerance; early stopping triggers on a constructed non-improving val loss; history length <= 50; function raises if given test arrays (not in signature); smoke run finishes in seconds.

### WP09 Evaluation metrics (R5)
- Goal: MAE, RMSE, MSE.
- Input: y_true, y_pred (price scale and scaled scale).
- Output: `src/metrics.py` (`mae`, `mse`, `rmse`, `evaluate(y_true, y_pred) -> dict`); `tests/test_metrics.py`.
- Acceptance: hand-computed small arrays match; rmse == sqrt(mse); shape mismatch raises; identical arrays give 0; works on numpy arrays of shape (n,) and (n,1).

### WP10 Plotting (R5)
- Goal: report figures.
- Input: `history.json`, y_true/y_pred arrays with dates.
- Output: `src/plots.py` (`plot_loss(history, path)`, `plot_pred(dates, y_true, y_pred, path)`); `tests/test_plots.py`.
- Acceptance: files written as PNG (dpi >= 150, labelled axes, legend, title with model and m); train and val curves in one plot; actual vs predicted over the test period; test checks files exist and are non-empty using a headless backend (Agg).

### WP11 Experiment runner (R6 owns; R4/R5 consult)
- Goal: one command runs the full pipeline for a model, m, seed, and writes artifacts.
- Input: config, CLI args `--model {cnn_lstm,baseline} --m {5,21,42} --seed N --stage {val,test}`.
- Output: `src/run_experiment.py`; `tests/test_run_smoke.py`; outputs `results/<model>_m<m>_s<seed>/{history.json, val_metrics.json, scaler.json, loss.png, weights}`; `results/summary_val.csv`; `results/test_final.json` (only with `--stage test`).
- Behaviour: stage `val` never reads test targets. Stage `test` requires explicit `--m` and `--confirm-final`, refuses to overwrite an existing `test_final.json`, and logs a timestamp (enforces single test evaluation).
- Acceptance: smoke test runs both models for 2 epochs on a synthetic CSV; `val` stage output contains no test metrics; second `test` call fails; run logs git commit hash, package versions, seed.

Tests for each package are listed with the package. Add `tests/conftest.py` (R6) with a tiny synthetic OHLCV fixture so tests need neither the real CSV nor a GPU.

---------------------------------------------------------------------

## 4. Experiment protocol

1. Fixed split (WP04): train 72%, validation 8%, test 20% of samples, chronological. Same split for both models.
2. Seeds: fixed list in config, default 5 seeds [0, 1, 2, 3, 4] if the 2 h budget allows; minimum 3. Every number in the report is mean +/- std over seeds. A seed controls python, numpy, framework, and deterministic-ops.
3. Selecting m: for m in {5, 21, 42}, train CNN-LSTM for each seed on train, early-stop on validation loss. Compute validation RMSE on the price scale (primary criterion), tie-break by validation MAE. Choose m with the lowest mean validation RMSE across seeds. Do the same independently for the baseline (it may choose a different m; report both, and also report the baseline at the CNN-LSTM's m for an apples-to-apples row).
4. Feature-set choice (B5) and any other discretionary choice (loss variant, ablation of medium) is made on validation only, before any test look, and recorded in the deviations log.
5. No hyperparameter outside m is tuned unless the paper's values fail to train; if tuned, tune on validation only and log it.
6. Final test evaluation: once, per model, at its selected m, for all seeds, using the weights saved at the best-validation epoch. Do not retrain on train+val unless the paper does (B4); if done, log it. Write `results/test_final.json`. If a bug is found afterwards, fix it, re-run the whole protocol, and note it; never choose among test outcomes.
7. Time budget: per run (one model, one m, one seed) well under 2 h on a free GPU. 3,000 rows and 50 epochs should take minutes; total of 2 models x 3 m x 5 seeds = 30 runs. Log wall time per run; if sum exceeds ~2 h, reduce seeds to 3.
8. Report both price-scale and scaled-scale metrics; state which one the paper's table corresponds to (B3/B4).
9. Sanity references to include in the discussion: a naive "tomorrow = today" persistence error on the test set (computed by WP09 only, no training), so the reader knows what a trivial model scores. This is an extra, not a replacement for the LSTM baseline.

---------------------------------------------------------------------

## 5. Deliverables checklist (mapped to guidelines)

| Guideline item | Deliverable | Path / owner | Done |
|----------------|-------------|--------------|------|
| Team code only (assumption: AI-written code allowed by instructor; state it) | AI-use statement and written instructor confirmation | report, contributions section; R1 | [ ] |
| Fixed random seeds | `set_seed`, seed list in config, seeds in result folder names | WP01, WP08; R4 | [ ] |
| Tune on validation only | `val` stage, selection table, no test access in val stage | WP11; R5 | [ ] |
| Test set used once | `test_final.json` guard, timestamp | WP11; R6 | [ ] |
| Time-based split | split dates stated in report | WP04; R3 | [ ] |
| Baseline on same split | WP07 with same windows/loss | R5 | [ ] |
| Training <= ~2 h on free GPU | wall-time log table | WP08/WP11; R4 | [ ] |
| README | setup, how to run, dataset link, results summary | `README.md`; R6 | [ ] |
| requirements.txt | pinned versions | `requirements.txt`; R6 | [ ] |
| Dataset link | URL and date in README | R3 | [ ] |
| Paper summary | 1 page: problem, model, data, results, limitations | report; R2 | [ ] |
| Dataset report | rows, date range, columns, missing values (9 Vol.), stats, class of Price=close check, plot of the series | report; R3 | [ ] |
| Preprocessing description | cleaning, features, windows, split, scaling | report; R3 | [ ] |
| Model block diagram with layer sizes | figure with shapes (m, F) -> ... -> (1) | report; R4 | [ ] |
| Hyperparameter table (paper vs ours) | generated by `config.to_table()` | report; R1 | [ ] |
| Results table | MAE, RMSE, MSE per model and m, mean +/- std; paper column from B3 | report; R5 | [ ] |
| Training curves | `loss.png` per run, one representative in report | WP10; R5 | [ ] |
| Actual vs predicted on test | `pred.png` | WP10; R5 | [ ] |
| Discussion | agreement/disagreement with paper, overfitting, small-data caveat, persistence reference, limitations (one index, one split, daily only) | report; R1 + R2 | [ ] |
| Member contributions | per-person table | report; R1 | [ ] |
| Cover sheet | filled template | R6 | [ ] |
| Slides | presentation | R6 | [ ] |
| Demo app (bonus, optional) | Gradio/Streamlit loading saved weights, show test predictions, no retraining | `app/`; R4, only after P6 | [ ] |

---------------------------------------------------------------------

## 6. Deviations log

Template (copy per entry; keep as table rows in `docs/DEVIATIONS.md`):

| ID | Date | Area | Paper / proposal says | We did | Reason | Impact on comparability | Decided by | Evidence (run/commit) |
|----|------|------|-----------------------|--------|--------|--------------------------|------------|-----------------------|

Expected first entries:

| ID | Area | Paper / proposal | Expected deviation | Status |
|----|------|------------------|--------------------|--------|
| D-01 | Features | Paper: 6 inputs (O, H, L, M, V, Ch), close is target only. Proposal wrongly listed close as an input | Input = 6 paper features; close used only as target. No ablation needed for the paper's set | Decided (paper, Sec. 3.2.2) |
| D-02 | Dataset | Paper uses its own market data | EGX 30 daily, 3,000 records, 2014-2026; different market, period, and size, so absolute errors are not comparable, only relative ordering | Certain |
| D-03 | Volume | n/a | 9 missing Vol. values forward-filled (no backfill) | Expected |
| D-04 | Price column | Paper uses close | "Price" treated as close after the B6 check; note if it fails | Pending B6 |
| D-05 | Scaler fit | Paper: "training part" | Fitted on the 72% training segment only, excluding validation | Expected |
| D-06 | Framework | Paper framework unknown/may differ | Framework per D1; causal padding implementation noted | Expected |
| D-07 | Seeds and repeats | Paper likely one run | Mean +/- std over seeds | Expected |
| D-08 | Look-back | Paper's m unknown (B4) | m in {5, 21, 42} chosen on validation | Expected |
| D-09 | Metric scale | Paper scale unknown | Report both price-scale and scaled-scale | Pending B4 |
| D-10 | Data volume | Paper size unknown | 3,000 rows gives about 2,400 train samples (72%), so risk of overfitting; early stopping used | Expected |
| D-11 | Layer order | Paper: Conv -> LSTM -> BN -> Dropout -> Dense | Follow if confirmed, else log | Pending B4 |

Paper numeric results: **TBD**, to be read from the PDF tables by R2:

| Model | m | MAE | RMSE | MSE |
|-------|---|-----|------|-----|
| Paper CNN-LSTM | TBD | TBD | TBD | TBD |
| Paper baseline LSTM | TBD | TBD | TBD | TBD |

---------------------------------------------------------------------

## 7. Task tracker

Status values: todo / doing / review / done. Update in this file by the owner of each row.

| ID | Task | Role | Depends on | Reviewer | Status |
|----|------|------|-----------|----------|--------|
| B1 | Obtain CSV, record source | R3 Data engineer | none | R1 | todo |
| B2 | Env, framework decision, requirements.txt | R6 (R1 decides D1) | none | R4 | todo |
| B3 | Fill paper numbers table | R2 Model researcher | none | R1 | todo |
| B4 | Confirm look-back, features, layer order, scale | R2 | none | R1 | todo |
| B5 | Decide 6 vs 7 features | R1 Leader | B4 | R2 | todo |
| B6/B7 | Price=close and date-order checks | R3 | B1 | R5 | todo |
| WP01 | Config | R1 | B4, B5 | R2 | todo |
| WP02 | Load and clean | R3 | B1, WP01 | R5 | todo |
| WP03 | Features | R3 | WP02, B5 | R2 | todo |
| WP04 | Windows and split | R3 | WP03 | R5 | todo |
| WP05 | Scaler | R3 | WP04 | R5 | todo |
| WP06 | CNN-LSTM | R4 CNN-LSTM implementer | WP01, B2 | R2 | todo |
| WP07 | Baseline | R5 Baseline and evaluation | WP01, B2 | R4 | todo |
| WP08 | Training loop | R4 | WP06, WP07 | R5 | todo |
| WP09 | Metrics | R5 | none | R4 | todo |
| WP10 | Plots | R5 | WP08 | R6 | todo |
| WP11 | Runner | R6 Integration | WP05, WP08, WP09, WP10 | R1 | todo |
| EXP | Validation runs, pick m | R4 (CNN-LSTM), R5 (baseline) | WP11 | R1 | todo |
| TEST | Single test evaluation | R1 triggers, R5 runs | EXP | R2 | todo |
| REP-a | Paper summary, discussion | R2 | B3 | R1 | todo |
| REP-b | Dataset and preprocessing sections | R3 | WP05 | R6 | todo |
| REP-c | Model diagram, hyperparameter table | R4 | WP06 | R2 | todo |
| REP-d | Results table, plots, baseline text | R5 | TEST | R1 | todo |
| REP-e | Assemble report, README, cover sheet, slides, deviations log | R6 | all | R1 | todo |
| DEMO | Optional Gradio/Streamlit app | R4 + R6 | TEST | R1 | todo |

Coordination rules: R1 runs a short weekly sync, owns the decisions list in Section 1, and signs off the test-run trigger. One package per branch; merge only with passing tests and a reviewer from the table. Keep the contributions table honest: it is built from this tracker and the git log.
