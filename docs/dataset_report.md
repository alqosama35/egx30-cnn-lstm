# Dataset report: EGX 30 daily historical data

Source file: `data/raw/EGX_30_Historical_Data.csv` (copied unchanged from the team upload).
SHA-256: `ebae40a59e2b12f8b77b28f3ace11bcafd2bee29a035857e42b62f18c852c57e`.
Source: https://github.com/markraouf10/EGX30-Analysis/blob/main/data/EGX_30_Historical_Data.csv (verified byte-identical to the team copy, SHA-256 ebae40a5…2c57e). The original data is from Investing.com (per the proposal). The source repository has no licence file. Reuse terms: **not confirmed; to be recorded here once known.**

## Structure
- Columns: Date, Price, Open, High, Low, Vol., Change %. A UTF-8 BOM precedes the first header.
- Date format MM/DD/YYYY, file order newest first. Numbers are quoted text with thousands commas; volume ends in "M"; change ends in "%".
- Rows: **3,001** (the proposal says 3,000; the file has 3,001 data rows).
- Date range: 2014-01-02 to 2026-05-05. Dates are unique and strictly increasing after sorting ascending.
- Missing values: **9** in `Vol.`; no other column has gaps.

## Checks (B6, B7)
| Check | Result |
|---|---|
| Price is the closing value | Yes. `Change %` equals the percentage change of Price within 0.005 percentage points (rounding). |
| Price range | min 5,713.4; median 13,023.5; max 52,719.1 |
| Open(t) equals Price(t-1) exactly | 1,904 of 3,001 rows (63%). Unusual for daily data; an Open of day t is still known at the start of day t, so using Open as an input does not leak the future. Stated as a property of the source. |
| High/Low consistent with Open and Price | **93 rows** violate it (for example 2025-04-06: Open 31,699.58 above High 31,016.04). Kept as provided; count reported. |
| Single-day Price repeats | 1 |

## Preprocessing decisions
1. Parse the Date with format `%m/%d/%Y`, sort ascending, keep the raw file untouched.
2. Strip commas, `%` and the `M` suffix; convert to float.
3. Volume: forward-fill the 9 missing values from the previous day (no backfill, so no future information). Deviation D-03.
4. OHLC inconsistencies: keep as provided and report the count (paper removes incomplete rows; we have none, only the 93 inconsistent ones, which we do not drop because dropping them would break the time order of the windows).
5. Features (paper, Sec. 3.2.2): Open, High, Low, Medium = (High+Low)/2, Volume, Change %. Target: next-day close (Price).

## Splits
Chronological 72% / 8% / 20% (train / validation / test), per the paper's 80/20 with the last 10% of the first 80% held out for validation. The counts below were built from the JSON files in `results/` by code available at git tag `full-version`, and the test period is the 20% chronological tail.

A window for target row `t` uses `m` input rows `X[t - m + 1 : t + 1]` and the next-day close `Price[t + 1]` as its label. The first and last target dates are the boundary dates returned by the split for each split's first and last target row. Raw CSV rows covered counts the contiguous rows touched by a split, including the `m - 1` history rows of its first window and the target row of its last window, so adjacent splits overlap by `m` rows (the previous split's last target row is part of the next split's first window).

| m | Split | Windows | First target date | Last target date | Raw CSV rows covered |
|---:|---|---:|---|---|---:|
| 5 | train | 2,157 | 2014-01-09 | 2022-11-14 | 2,162 |
| 5 | validation | 240 | 2022-11-15 | 2023-11-12 | 245 |
| 5 | test | 599 | 2023-11-13 | 2026-05-04 | 604 |
| 21 | train | 2,146 | 2014-02-03 | 2022-11-21 | 2,167 |
| 21 | validation | 238 | 2022-11-22 | 2023-11-15 | 259 |
| 21 | test | 596 | 2023-11-16 | 2026-05-04 | 617 |
| 42 | train | 2,130 | 2014-03-04 | 2022-11-28 | 2,172 |
| 42 | validation | 237 | 2022-11-29 | 2023-11-21 | 279 |
| 42 | test | 592 | 2023-11-22 | 2026-05-04 | 634 |
