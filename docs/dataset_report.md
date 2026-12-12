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

## Splits (planned)
Chronological 72% / 8% / 20% (train / validation / test), per the paper's 80/20 with the last 10% of the first 80% held out for validation. Exact row boundaries and dates are written by the split code and recorded here once computed.
