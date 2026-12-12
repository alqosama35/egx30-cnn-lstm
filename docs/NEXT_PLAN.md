# Next plan: packaging, report material, plot, bonus model, demo

Status of the repo at planning time: protocol runs are done (RESULTS.md, REPRODUCTION.md). Venv has
tensorflow_cpu 2.22.0, keras 3.16.0, numpy 2.5.5, pandas 3.1.2, scikit-learn 1.10.0, matplotlib 3.11.2,
pytest 9.2.0, finance-datareader 0.9.208. The README still says "skeleton only". `weights.keras` exists per run
(gitignored via `*.keras`); `scaler.json` per run holds train-only bounds (scope `train`, m=5).

Conventions for every WP: write a brief, agent adds tests first, `pytest -q` passes offline, no test writes into
`results/` (use `tmp_path`), no WP edits any `test_final.json`, `summary_val.csv` or `persistence_test.json`.

## Decisions the human must make (recommendation first)

| # | Decision | Recommendation |
|---|---|---|
| H1 | Academic integrity: guidelines section 11 forbids AI-written code, and the README says code is team-written. Much of this repo was agent-generated. | Decide and state the truth in README and report. Team members must read, run and be able to explain every file; do not assert "no AI wrote this" if untrue. Ask the instructor if unsure. This outranks every other item. |
| H2 | Demo framework | Gradio (see WP-E). |
| H3 | Bonus change | Next-day change target with linear output (WP-D). One change only. |
| H4 | Claim to beat the paper? | No. Skip the paper-dataset check (WP-D4) unless time allows; claim only "better than our own original CNN-LSTM on EGX 30". |
| H5 | Reuse existing original-model test results as the "without change" arm | Yes (no second test pass for the original). Disclose. |
| H6 | EGX CSV reuse terms and link (dataset_report says Investing.com, terms unconfirmed) | Confirm the exact source URL and licence; commit the CSV only if allowed, else give the link and the SHA-256 in README. |
| H7 | Bonus decision margin (D2 below) | 5 percent lower mean validation RMSE and at least 2 of 3 seeds better. Fix before any run. |

## Dependency graph and order

```
WP-A1 requirements  ──►  WP-A2 README (needs A1, and final status after the others)
WP-B  report model  (independent)
WP-C  actual-vs-pred plot (independent; its output feeds README/report)
WP-D1 variant code ──► WP-D2 validation runs ──► WP-D3 decision ──► WP-D4 test pass ──► WP-D5 write-up
WP-E  demo (needs only existing runs; later optionally lists the bonus model)
```
Parallel batch 1: A1, B, C, D1, E (disjoint files, except see conflict note). Batch 2: D2 (long; CPU), then D3,
D4, D5 sequentially. A2 last (final status, links to figures and docs). Conflict note: D1 and C and E all touch
data preparation helpers; share one new module `src/inference.py` (created in WP-C, reused by E and D1 tests)
so C must merge first, or C and E each import from `src.run_experiment._build_clean_windows` read-only and do not
edit it. Recommended: C first (small), then E and D1 in parallel.

---

## WP-A1: requirements.txt

- Goal: reproducible environment, pinned to the versions actually installed.
- Inputs: `.venv/bin/pip freeze` (agent reads versions; do not guess), Python 3.12.3.
- Outputs: `/home/osama-server/projects/dl/requirements.txt`.
- Content: numpy==2.5.5, pandas==3.1.2, scikit-learn==1.10.0, matplotlib==3.11.2, pytest==9.2.0,
  tensorflow-cpu==2.22.0, keras==3.16.0 (pulled by TF; pin it), finance-datareader==0.9.208, gradio==<installed
  version after WP-E installs it>. Pillow only if a direct dependency. Comment header: Python 3.12, CPU only.
- Acceptance: a fresh venv (`python3.12 -m venv /tmp/x`, `pip install -r requirements.txt`) imports every package
  and `pytest -q` passes; no extra unpinned lines; pip resolves with no conflict.
- Tests: `tests/test_requirements.py` parses the file (no network): every line is `name==version`, no duplicates,
  and each non-stdlib top-level module imported under `src/`, `scripts/` and `app/` has an entry (name map:
  sklearn -> scikit-learn, FinanceDataReader -> finance-datareader, tensorflow -> tensorflow-cpu).
- Dependencies: gradio line is filled after WP-E; all else immediate.

## WP-A2: README rewrite

- Goal: a grader can run everything from the README alone.
- Inputs: current README, RESULTS.md, REPRODUCTION.md, `src/run_experiment.py` CLI, `scripts/fetch_paper_indices.py`,
  all WP outputs below.
- Outputs: `/home/osama-server/projects/dl/README.md` (replace the status and setup sections, keep citation).
- Required sections: (1) summary and paper citation; (2) setup (`python3.12 -m venv .venv`, `pip install -r
  requirements.txt`; CPU only; `pytest -q`); (3) data: EGX file path and layout, SHA-256 from dataset_report.md,
  source note and link (H6), paper data via `.venv/bin/python scripts/fetch_paper_indices.py` (needs network,
  writes `data/paper/`, manifest `data/paper/MANIFEST.json`); (4) run commands: validation stage
  `python -m src.run_experiment --model cnn_lstm --m 5 --seed 0 --stage val`; test stage with `--confirm-final`
  and the exit codes 2 and 3 (single-test-evaluation rule); `--scaler-scope {train,all}`; `--out-dir`; (5) how to
  reproduce tables (which commands produce `results/summary_val.csv`, per-run `test_final.json`,
  `persistence_test.json`; point to RESULTS.md and REPRODUCTION.md; state the runtime per run, about 16 s for
  m=5 on CPU per run_info); (6) the demo command; (7) output layout: `results/<model>_m<m>_s<seed>/` with
  history.json, loss.png, run_info.json, scaler.json, val_metrics.json or test_final.json, weights.keras
  (gitignored; must be regenerated, not in the repo), `results/figures/`, `results/bonus/`; (8) academic-integrity
  note per H1; (9) status: what is done, what is not (state the headline honestly: neither model beats
  persistence; bonus outcome whatever it is); (10) layout tree.
- Acceptance: every command in the README was executed by the agent (val-stage smoke with `--epochs 2` into a
  temp `--out-dir`, never into `results/`) or is marked "not run here"; no claim without a file to back it; the
  headline numbers match RESULTS.md exactly.
- Tests: `tests/test_readme.py` (offline): README mentions each required section heading; every path-like token in
  backticks that starts with `src/`, `scripts/`, `docs/`, `data/` or `tests/` exists on disk (results paths
  excluded because they are generated); every `--flag` shown exists in `build_parser()` help.
- Dependencies: A1; do last.

## WP-B: report model material

- Goal: report item 4 (block diagram with layer sizes; paper vs ours hyperparameters).
- Inputs: `src/config.py`, `src/models/cnn_lstm.py`, `docs/PLAN.md` B4 (paper Table 1, Sec. 3.2.2/3.2.4 values:
  Conv1D 32, k=3, stride 1, causal, ReLU; LSTM 128 tanh; BatchNorm; Dropout 0.2; Dense 1 ReLU; Huber; Adam
  0.0005; batch 32; 50 epochs max; early stopping patience 10; Glorot init; no shuffling), the paper PDF if the
  agent can read it (agent must open the paper's Table 1 and Sec. 3.2.4 and cite page numbers; where a value cannot
  be verified mark "from PLAN.md B4, not re-verified").
- Outputs: `/home/osama-server/projects/dl/docs/REPORT_MODEL.md`; `/home/osama-server/projects/dl/docs/figures/cnn_lstm_block.png`
  (render with matplotlib boxes and arrows; mermaid is fine in the .md but is not rendered in Word/PDF, so the PNG
  matters; do not require a mermaid CLI).
- Content: shape table for m=5 and F=6 (Input 5x6, Conv1D 5x32, LSTM 128, BatchNorm 128, Dropout 128, Dense 1)
  with parameter counts taken from `model.summary()` at runtime (agent runs it, pastes the numbers; Conv1D
  6*3*32+32=608, LSTM 4*128*(32+128+1)=82,432, BatchNorm 512 (256 trainable), Dense 129; the agent must verify);
  note shapes change with m only in the first dimension; hyperparameter table with columns Parameter, Paper
  (source section), Ours (config field), Same?; list our deviations: train-only scaling (D-05), split 72/8/20 by
  rows, seeds, features include Medium, EGX target is close.
- Acceptance: every "Ours" value is produced by a script from `default_config()` (script kept in the repo under
  `scripts/make_report_model.py`; the md is its output so it cannot drift); PNG exists and is readable at 150 dpi.
- Tests: `tests/test_report_model.py`: the generator function returns a table whose "Ours" column equals
  `dataclasses.asdict(default_config())` values; the layer-size list equals the layers of `build_cnn_lstm(5, 6,
  cfg)` (skip with `importorskip("tensorflow")` if absent); PNG generation writes into `tmp_path`.
- Dependencies: none. Re-run its generator after WP-D if the bonus model changes the table (add a bonus column
  or a second table "paper vs original vs improved").

## WP-C: actual-vs-predicted plot from saved weights

- Goal: figure of actual and predicted EGX 30 closes over the test period, m=5, CNN-LSTM, seed 0 required,
  seeds 1-4 optional (separate files plus optional mean-prediction overlay).
- Inputs: `results/cnn_lstm_m5_s{0..4}/weights.keras`, `scaler.json`, `run_info.json` (confirm `scaler_scope`
  is train; WP-C must read it and fail loudly if `all`), `data/raw/EGX_30_Historical_Data.csv`, config.
- Outputs: `/home/osama-server/projects/dl/src/inference.py` (new: `load_run(run_dir)` returning model and
  `FeatureScaler.from_dict`; `predict_price(model, scaler, X_windows)` returning price-scale predictions),
  `/home/osama-server/projects/dl/scripts/plot_test_predictions.py`, outputs
  `/home/osama-server/projects/dl/results/figures/egx_cnn_lstm_m5_s0_actual_vs_pred.png` (and `_s1..s4`,
  `_all_seeds.png` if done). Include a persistence line optionally as a third series; plot_actual_vs_predicted
  takes only two series, so either add an optional `extra_series` argument (backwards compatible, test it) or
  skip persistence.
- Method: reuse `_build_clean_windows` (read-only) to get the test split; scale with the loaded scaler (never
  refit); `model.predict`; inverse with `scaler.inverse_target`; dates for the plotted point are the date of the
  predicted day, that is `clean_df.Date[idx + 1]` (the repo's `dates` are the feature-row date t, the target is
  Price[t+1]); y_true is `yw`.
- Hard constraints (risk R1): the script never calls `_evaluate_test`, never prints or saves metrics, never writes
  any JSON, never trains, and refuses an `--out` path outside `results/figures/`. Use `weights.keras` as saved
  by ModelCheckpoint (best validation epoch). Check it loads: weights were written by the test-stage runs, so
  they are the same weights the reported test numbers came from.
- Acceptance: figure shows the predictions saturating below the actual rising prices (expected, see RESULTS.md);
  `git status` shows no changed tracked files under `results/`; sanity check by the agent: recomputing RMSE
  internally for a single assertion only (not saved, not printed) matches `test_final.json` for s0 within 1e-3
  relative; if it does not, report the mismatch and stop, since that would mean the saved weights are not those
  evaluated.
- Tests (offline, tmp_path): build a tiny model with `build_cnn_lstm`, save to `tmp_path/weights.keras`, write a
  synthetic scaler.json and CSV (use `make_csv` fixture), call `load_run` and `predict_price`, assert shape and
  inverse-scaling round trip; test that the script function writes only under the given output directory and
  creates no `*.json`; test the date alignment (first plotted date equals the day after the first test window's
  last row).
- Dependencies: none (merge before E and D1 if they reuse `src/inference.py`).

## WP-D: bonus improved model (guidelines section 9)

### The change (one only)
Predict the next-day change instead of the price level: target `delta[t] = Price[t+1] - Price[t]`, output layer
linear (a ReLU output cannot be negative, and the delta is signed, so the two are one change, not two). Price
forecast = `Price[t] + delta_hat`. Why: persistence (RMSE 491 on test) beats both models (5,639 and 11,232);
the level target forces the net to learn the index level, which leaves its training range and saturates the
scaled output. The delta lives in a stable range, so the network only has to learn the move. `Price[t]` is the
close known at prediction time (not a model input in the original; it is the same quantity persistence uses).
Honest expectation: the variant should land near persistence; it may not beat it. The bonus requires beating the
original model only.

Delta scaling (leakage-safe): scale delta by train-only statistics, `delta_scaled = delta / s` where `s` =
std of train deltas (or MinMax on train deltas; recommend divide by train std, no shift); the persisted
scaler gets two new keys without changing `FeatureScaler.to_dict` for old runs (add a backwards-compatible
`target_mode` field; old files without it mean `level`). Input features stay exactly as in the original (same
train-only MinMax) so the only differences are target definition and output activation.

### WP-D1: variant implementation
- Goal: add `--variant {level,delta}` (default `level`, so all existing behaviour and tests are unchanged).
- Outputs: edits to `src/models/cnn_lstm.py` (parameter `output_activation`, default `"relu"`),
  `src/run_experiment.py` (variant flag; run directory name `cnn_lstm_delta_m5_s{seed}`, so the refusal rule's
  run-name match keeps variants apart; default out-dir for the variant `results/bonus/`; metrics always
  reconstructed to price scale before `all_metrics`; scaled-scale metrics defined as MinMax of the reconstructed
  price with the same train price scaler as the original, so they are comparable), `src/data/scaling.py`
  (delta target scaler), `src/config.py` (new fields, defaults leave the original unchanged: assert in a test
  that `default_config()` fields for the original are unchanged), and `summary_val.csv` writing the variant
  name in the `model` column (`cnn_lstm_delta`) so no original row is altered.
- Acceptance: with `--variant level` outputs are byte-identical in `val_metrics.json` metrics to the existing
  m=5 s0 run (deterministic ops; if not bit-identical, within 1e-6, and say so); delta variant's
  `val_metrics.json` has price-scale metrics; no test array reaches variant training or validation; the
  `--stage test` refusal rule still works for the variant (exit 3 on repeat, exit 2 without confirm).
- Tests: synthetic-CSV smoke for variant delta (val stage, 2 epochs, tmp out-dir); reconstruction test
  `Price[t] + delta_hat` equals the manual sum; train-only scaling test (changing validation or test deltas does
  not change the stored scale); output layer has linear activation for delta and relu for level; second test
  call returns exit 3; the existing test suite stays green.
- Dependencies: none (C first if sharing `inference.py`; also teach `load_run` to handle `target_mode`, which E
  needs).

### WP-D2: validation runs (selection set only)
- Procedure (written now, executed unchanged): m = 5 fixed (already selected on validation in the protocol; do
  not reopen m). Runs, all `--stage val`, seeds 0, 1, 2: original CNN-LSTM level target (reuse the existing
  `summary_val.csv` rows for cnn_lstm m=5 seeds 0-2 if the code and git commit are unchanged; otherwise rerun) and
  `--variant delta` seeds 0, 1, 2 into `results/bonus/`. Metric: validation RMSE on the price scale, mean over 3
  seeds; secondary: MAE and the validation persistence RMSE (computed on validation only, by a new
  `val_persistence` helper that takes no test input).
- Output: `results/bonus/summary_val.csv`, `docs/BONUS.md` section "Validation".
- Acceptance: exactly 3 variant val runs, no hyperparameter other than the one change is touched; no iteration
  over alternatives to pick the best. A pre-registered optional ablation is allowed, validation only, and counts
  as a second candidate: if the team wants it (linear output with level target), it must be named in this file
  before any run and the rule below applies to both candidates with a Bonferroni-style strictness (the 5
  percent margin applies to the better of the two; the other is just reported). Recommendation: skip it.
- Tests: none new beyond D1 (runs are executed, not coded); a check script `scripts/check_bonus_val.py` verifies
  the CSV has 3 rows per arm with distinct seeds, that no `test_final.json` exists under `results/bonus/`
  before D4 (test-set guard), and prints the means.
- Dependencies: D1. Runtime: about 16 s per run for m=5 on CPU, so minutes.

### WP-D3: decision (decision rule, fixed now)
- Rule D2: adopt the delta variant if and only if its mean validation RMSE (price scale, 3 seeds) is at least 5
  percent lower than the original's mean validation RMSE AND it is lower than the original on at least 2 of 3
  seeds. Otherwise the change is rejected: no test pass for the variant, the bonus is reported as "tried, not
  adopted" with the validation table. The decision is written into `docs/BONUS.md` and committed BEFORE D4 runs
  (the commit hash is quoted in the write-up). If the rule fails, do not tweak the change and retry on
  validation (that is selection on validation of a new candidate, allowed only if it was declared before; a new
  idea is a new candidate with its own written rule).
- Acceptance: committed decision file with seeds, values, rule outcome.

### WP-D4: the single test pass (disclosed second test evaluation)
- Risk R2: the test set is not virgin. The EGX test period was already evaluated for the original model
  (RESULTS.md) and in the paper-scaling ablation. This pass is a second, disclosed use of the test set for the
  bonus comparison. It must be done once, for the variant only, and nothing may be changed afterwards based on it.
  Do not rerun after seeing results; if a bug is found, rerun the whole bonus protocol and state it.
- Procedure: only if D3 adopted. `python -m src.run_experiment --model cnn_lstm --variant delta --m 5 --seed
  {0,1,2} --stage test --confirm-final --out-dir results/bonus`. The original arm uses the existing
  `results/cnn_lstm_m5_s{0,1,2}/test_final.json` (H5: no new test evaluation of the original; seeds 0-2 of the
  five). Report 3-seed means for the original from seeds 0-2 only (the 5-seed mean in RESULTS.md differs; label it).
  Persistence stays the reference line.
- Output: `results/bonus/cnn_lstm_delta_m5_s{0,1,2}/test_final.json`, `results/bonus/persistence_test.json`
  copied or recomputed identically.
- Acceptance: three new test_final.json, each created once; `git status` shows no changed original results.

### WP-D5: write-up
- Output: `/home/osama-server/projects/dl/docs/BONUS.md`: what changed, why (persistence argument, saturation
  evidence from RESULTS.md), with versus without table (validation selection table, test table with mean and
  std over 3 seeds, price scale primary, scaled scale secondary, persistence row), loss curves, an
  actual-vs-predicted plot for the variant (via WP-C code with `load_run`), disclosure paragraph (second test
  evaluation, original arm reused, same split, same seeds 0-2, scaling train-only, no leakage), and limitation
  paragraph (whatever happens versus persistence). Also an "Open items" line saying the paper-dataset check was
  not done unless D4-opt is done.
- Acceptance: every number is read from files by a script (`scripts/make_bonus_tables.py`), not typed; the claim
  words follow the result (no "improved" if the rule failed).
- Tests: table builder with synthetic JSON in `tmp_path`; asserts mean/std and the 3-seed restriction.

### WP-D4-opt: paper-dataset check (optional, only for H4 = claim to beat the paper)
- Cost: 9 datasets x 3 windows... at minimum the 9 cells at one window each, 3 seeds, 2 models = 54 runs
  plus a paper-scaling mode for the delta variant (the delta target under whole-series scaling needs its own
  definition), a second or third use of those test sets, and a comparison to the paper's Table 3 that the
  27-cell reproduction already showed we cannot match (13/27 MSE cells better). Estimated 1-2 days including
  review. Recommendation: skip. If done, the original model arm already exists in `results/paper/` (3 seeds), so
  only the variant arm (27 runs for 9 cells x 3 windows) is new; choose one window by validation per dataset
  before testing, and report mean over the cells with the paper values alongside, without the word "beats"
  unless the mean of the cells is lower and the spread is stated.

---

## WP-E: demo app

- Framework: Gradio. Reasons: one `gr.Interface`/`Blocks` file, no server code, runs on localhost with no
  network once installed (set `analytics_enabled=False`; check the app makes no external call: launch with
  `share=False`), simple matplotlib figure output (`gr.Plot`) that reuses `plot_actual_vs_predicted`, and
  `gr.Dataframe` for the 5x6 input table. Streamlit is also fine but reruns the script per interaction and
  makes the unit test of the prediction function harder; no benefit here.
- Goal: load a saved run, take the last m=5 days of Open/High/Low/Medium/Vol./Change % (editable table, with
  a button "Fill with the last 5 days of the dataset" and an option "choose a test-period end date"), show the
  predicted next close in price units and a plot of the 5 input closes plus the prediction (and, if the
  dataset is used, the actual next close when known).
- Inputs: `results/cnn_lstm_m5_s0/weights.keras` and `scaler.json` (default; a dropdown lists available runs by
  scanning `results/**/weights.keras`); the CSV for the sample fill; `src/inference.py` from WP-C.
- Outputs: `/home/osama-server/projects/dl/app/demo.py` (thin UI only) and
  `/home/osama-server/projects/dl/app/predict.py` (pure functions: `validate_window(df)`, `predict_next_close(run_dir,
  window)`; Medium computed as (High + Low) / 2 so the user does not enter it). Run: `python -m app.demo`.
- Behaviour and honesty: show a visible banner "Research demo, not trading advice; this model scores worse than
  persistence on the EGX test period" (RESULTS.md); warn when inputs fall outside the train range stored in
  scaler.json (extrapolation, the documented failure mode); also display the persistence value (today's close)
  next to the prediction. Close prices of the window are optional input only for the plot; the model does not
  take close as an input (features are O, H, L, M, V, Change %).
- Acceptance: starts offline with the network disabled (agent runs with no network or states it could not
  verify), predicts for the s0 model, handles wrong shapes, NaN, a missing weights file with a clear message,
  and a delta-variant run if present (via `target_mode`, requires the latest close for reconstruction: add a
  required "last close" cell in that case).
- Tests (no network, tmp_path): `predict_next_close` with a tiny saved model and synthetic scaler; validation
  errors for wrong row count (not 5), NaN, negative volume; Medium derived correctly; out-of-range warning
  flag; a test that importing `app.predict` does not import gradio (`sys.modules` check) so tests do not need a
  UI; `demo.py` smoke only `importorskip("gradio")` and builds the Blocks object without launching.
- Dependencies: C (`src/inference.py`); optional D1 for the delta mode (can be added after D4).

---

## Risks that could invalidate a result

| Id | Risk | Guard |
|---|---|---|
| R1 | C or E touch test data and leak into decisions or overwrite `test_final.json` | Scripts write only under `results/figures/`; tests assert no JSON written; sanity check against s0 `test_final.json` is internal and not printed; `git status` clean for tracked results after each WP. |
| R2 | Test reuse: the EGX test set was already used (protocol runs, paper-scaling ablation) | Bonus test pass declared a second, disclosed evaluation, done once, variant only; decision rule committed before it; no post-hoc changes. |
| R3 | Selecting the change or m with test numbers | Candidate and rule are fixed here from validation and the persistence observation only. The persistence idea comes from the test result of the original runs (RESULTS.md says persistence wins): this is a weak form of test-informed design. Disclose it in BONUS.md; the selection itself still uses validation only. |
| R4 | Scaling leakage | Variant uses train-only scaling of features and of delta; never `--scaler-scope all`; D2 compares both arms under `train` scope; `run_info.json` records scope, the check script asserts it. |
| R5 | Unequal arms: reusing old original runs when code changed | Compare git commit in `run_info.json`; if code under `src/` changed in a way that affects the original (D1 touches shared files), rerun the original validation runs, and keep the old test results (they are what they are). The D1 byte-identity test guards this. |
| R6 | Deterministic ops: retraining in the test stage gives weights that differ from the val stage | Report that val and test stage train separately; same seed and deterministic flags; not an error, but note it. |
| R7 | Seed averaging mix-up (5 seeds in RESULTS.md, 3 for the bonus) | Label every table with the number of seeds; for the original arm in the bonus recompute 3-seed means from seeds 0-2. |
| R8 | Delta target scale ambiguity: price-scale RMSE vs scaled-scale RMSE are not comparable between target definitions | Report price scale primary; scaled-scale only through the common train price MinMax. |
| R9 | Keras load failures (version drift) | requirements pins tensorflow-cpu 2.22.0 and keras 3.16.0; `load_run` raises a clear error naming the versions in `run_info.json`. |
| R10 | Demo shows a poor model as if useful | Banner and persistence comparison (WP-E). |
| R11 | `weights.keras` is gitignored: graders cannot run C or E from a fresh clone | README states runs must be regenerated (about 16 s each, commands given); optionally commit one small s0 weights file with an explicit `.gitignore` exception (about 1 MB; recommend yes for the demo, decision H8: commit `results/cnn_lstm_m5_s0/weights.keras` and `scaler.json`). |

## Definition of done

All new tests pass offline (`pytest -q`); no tracked file under `results/` changed except additions under
`results/figures/` and `results/bonus/`; README commands verified; REPORT_MODEL.md, BONUS.md, figure and demo
exist; the integrity note (H1) is settled by the team, not by an agent.

## WP-F: project cleanup, comments and docs simplification (run after WP-G; not started)

- Goal: keep only the files the course and the report need; simplify code comments and docs without changing behaviour.
- Blocked until the corrected test runs (WP-G) finish, because they write into `results/`.
- Inventory first (read-only): list every tracked and untracked file, its size, and whether anything references it
  (`grep -r` over src/, scripts/, tests/, docs/, README.md). Write `docs/tables/cleanup_inventory.md`.
- Classes:
  1. KEEP: source, tests, README, requirements.txt, docs the report cites, data/raw CSV, the final results and
     figures the report uses, the superseded-run archive only if the report cites it.
  2. DELETE candidates: superseded or throwaway outputs (`results_superseded_buggy/` once the report is final,
     stale scratch scripts, unreferenced docs, duplicate figures, generated caches), with the git history as the
     recovery path.
  3. REVIEW: anything unclear; ask the human.
- Approval gate: the human approves the DELETE list before any file is removed. Nothing is deleted without that approval.
- Code and doc comments: summarise and shorten them. Keep docstrings that describe contracts (inputs, outputs,
  test-set rules). Remove commentary about past bugs, history and decision logs from code; that belongs in the docs.
  Behaviour must not change: run the full test suite before and after; the corrected validation run for one seed
  must reproduce its recorded metrics exactly.
- Docs: merge duplicates, remove stale status text, keep one source of truth per number (generated tables where
  possible), and keep every correction note factual.
- Acceptance: `git status` clean after commits, pytest passes, README paths all exist, no doc cites a deleted file.
- Dependencies: WP-G (corrected results and report) must be complete first.
