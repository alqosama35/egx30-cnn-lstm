# EGX scaling ablation (CNN-LSTM, price scale)

Every value is read by `scripts/make_egx_ablation.py` from saved `test_final.json` files; no number is typed in by hand. Cells are the mean ± sample standard deviation (`ddof = 1`) over the seeds present, and `n` is shown. Errors are in EGX 30 points.

| Scaling | m | n | MAE (price) | RMSE (price) |
|---|---:|---:|---:|---:|
| Train-only scaling (protocol) | 5 | -- | -- | -- |
| Whole-series scaling (scope all) | 5 | 5 | 6,589.6 ± 10,278.6 | 7,301.6 ± 10,918.1 |
| Train-only scaling (protocol) | 21 | 5 | 1,078.1 ± 513.3 | 1,403.8 ± 647.3 |
| Whole-series scaling (scope all) | 21 | 5 | 3,123.0 ± 1,159.0 | 3,776.8 ± 1,126.9 |
| Train-only scaling (protocol) | 42 | -- | -- | -- |
| Whole-series scaling (scope all) | 42 | 5 | 5,406.5 ± 3,024.1 | 6,880.1 ± 4,175.4 |

The corrected protocol test runs are present for m = 21; they are missing for m = 5, m = 42 (the corrected run kept those windows for validation only, so the `results/cnn_lstm_m<m>_s*` folders have no `test_final.json`).

Only the price scale is shown. The two scalings have different MinMax ranges, so their scaled-scale values are not comparable; the price scale is the fair comparison. The scope-all runs are the paper-style whole-series scaling, kept as an ablation and never mixed into the protocol table.
