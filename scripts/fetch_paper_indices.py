"""Download the Song & Choi (2023) index datasets and write EGX-shaped CSVs.

Run from the repository root::

    .venv/bin/python scripts/fetch_paper_indices.py

Each CSV mirrors ``data/raw/EGX_30_Historical_Data.csv`` so that
:func:`src.data.loading.clean` can consume it unchanged: newest-first
``MM/DD/YYYY`` dates, quoted fields, two-decimal prices without thousands
commas, volumes in millions with an ``M`` suffix and percentages with ``%``.
``FinanceDataReader`` is imported lazily so this module can be imported by the
tests without (and without triggering) any network access.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

COLUMNS: tuple[str, ...] = (
    "Date",
    "Price",
    "Open",
    "High",
    "Low",
    "Vol.",
    "Change %",
)

# key -> FinanceDataReader symbol and inclusive date range.
DATASETS: dict[str, dict[str, str]] = {
    "dax_long": {"symbol": "GDAXI", "start": "2014-10-24", "end": "2019-12-31"},
    "dow_long": {"symbol": "DJI", "start": "2000-01-01", "end": "2019-12-31"},
    "sp500_long": {"symbol": "S&P500", "start": "2000-01-01", "end": "2019-12-31"},
    "dax_s1": {"symbol": "GDAXI", "start": "2017-01-01", "end": "2019-12-31"},
    "dow_s1": {"symbol": "DJI", "start": "2017-01-01", "end": "2019-12-31"},
    "sp500_s1": {"symbol": "S&P500", "start": "2017-01-01", "end": "2019-12-31"},
    "dax_s2": {"symbol": "GDAXI", "start": "2019-01-01", "end": "2021-12-31"},
    "dow_s2": {"symbol": "DJI", "start": "2019-01-01", "end": "2021-12-31"},
    "sp500_s2": {"symbol": "S&P500", "start": "2019-01-01", "end": "2021-12-31"},
}


def repo_root() -> Path:
    """Return the repository root (the parent of ``scripts/``)."""
    return Path(__file__).resolve().parents[1]


def finance_datareader_version() -> str:
    """Import FinanceDataReader lazily and return its version string."""
    import FinanceDataReader as fdr  # noqa: PLC0415 - defer the heavy import

    return str(getattr(fdr, "__version__", "unknown"))


def fetch(symbol: str, start: str, end: str) -> pd.DataFrame:
    """Download one index series with FinanceDataReader."""
    import FinanceDataReader as fdr  # noqa: PLC0415 - keep module import network-free

    return fdr.DataReader(symbol, start, end)


def _format_volume(value: object) -> str:
    """Render a raw share count as millions, or blank for zero/missing."""
    if pd.isna(value) or float(value) == 0.0:
        return ""
    return f"{float(value) / 1_000_000.0:.2f}M"


def _format_change(value: object) -> str:
    """Render a percentage; the first row has no prior day and becomes 0.00%."""
    if pd.isna(value):
        return "0.00%"
    return f"{float(value):.2f}%"


def build_csv_frame(raw: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Format raw OHLCV rows into the EGX layout, newest first.

    The input is expected to be ascending by date. FinanceDataReader emits
    exchange-holiday placeholder rows whose OHLC values are all NaN; those
    cannot survive the loader, so they are removed first. Percentage changes
    are then computed *before* any further row is removed, so the first kept
    row retains the change implied by the dropped row's close. Only leading
    zero/missing-volume rows are dropped; interior blanks are preserved for
    the loader's forward fill.

    Returns the formatted frame and the number of leading rows dropped.
    """
    if raw.empty:
        raise ValueError("Cannot build a CSV frame from an empty download")

    frame = raw.copy()
    frame.index = pd.to_datetime(frame.index)
    frame = frame.sort_index()

    has_prices = frame[["Open", "High", "Low", "Close"]].notna().all(axis=1)
    frame = frame.loc[has_prices]
    if frame.empty:
        raise ValueError("Every downloaded row has missing OHLC prices")

    closes = frame["Close"].astype(float)
    change = closes.div(closes.shift(1)).sub(1.0).mul(100.0)
    volume = pd.to_numeric(frame["Volume"], errors="coerce")
    missing_volume = volume.isna() | volume.eq(0.0)

    leading = 0
    for is_missing in missing_volume.to_list():
        if not is_missing:
            break
        leading += 1
    if leading == len(frame):
        raise ValueError("Every downloaded row has zero or missing volume")

    kept = frame.iloc[leading:]
    kept_change = change.iloc[leading:]

    rows = [
        (
            date.strftime("%m/%d/%Y"),
            f"{float(row['Close']):.2f}",
            f"{float(row['Open']):.2f}",
            f"{float(row['High']):.2f}",
            f"{float(row['Low']):.2f}",
            _format_volume(row["Volume"]),
            _format_change(chg),
        )
        for (date, row), chg in zip(kept.iterrows(), kept_change)
    ]

    formatted = pd.DataFrame(rows, columns=list(COLUMNS))
    return formatted.iloc[::-1].reset_index(drop=True), leading


def write_csv(frame: pd.DataFrame, path: str | Path) -> Path:
    """Write a formatted frame as an all-quoted UTF-8 CSV and return the path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(frame.loc[:, list(COLUMNS)].itertuples(index=False, name=None))
    return destination


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _date_bounds(frame: pd.DataFrame) -> tuple[str, str]:
    """Return the ISO first and last dates of a formatted frame."""
    dates = pd.to_datetime(frame["Date"], format="%m/%d/%Y")
    return dates.min().strftime("%Y-%m-%d"), dates.max().strftime("%Y-%m-%d")


def main() -> int:
    """Download all nine datasets, write the CSVs and the manifest."""
    output_dir = repo_root() / "data" / "paper"
    version = finance_datareader_version()
    entries: dict[str, dict[str, object]] = {}
    summaries: list[str] = []

    for key, spec in DATASETS.items():
        try:
            raw = fetch(spec["symbol"], spec["start"], spec["end"])
        except Exception as exc:  # noqa: BLE001 - report a clean CLI error
            print(f"{key}: download failed: {exc}", file=sys.stderr)
            return 1
        if raw is None or raw.empty:
            print(
                f"{key}: no rows returned for {spec['symbol']} "
                f"({spec['start']} to {spec['end']})",
                file=sys.stderr,
            )
            return 1

        try:
            frame, dropped = build_csv_frame(raw)
        except ValueError as exc:
            print(f"{key}: {exc}", file=sys.stderr)
            return 1

        path = write_csv(frame, output_dir / f"{key}.csv")
        first_date, last_date = _date_bounds(frame)
        entries[key] = {
            "symbol": spec["symbol"],
            "start": spec["start"],
            "end": spec["end"],
            "rows_written": int(len(frame)),
            "leading_rows_dropped": int(dropped),
            "zero_or_missing_volume_rows": int((frame["Vol."] == "").sum()),
            "first_date": first_date,
            "last_date": last_date,
            "sha256": sha256_file(path),
            "finance_datareader_version": version,
        }
        summaries.append(
            f"{key}: {len(frame)} rows, dropped {dropped}, {first_date} -> {last_date}"
        )

    manifest = {"finance_datareader_version": version, "datasets": entries}
    (output_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )

    for line in summaries:
        print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
