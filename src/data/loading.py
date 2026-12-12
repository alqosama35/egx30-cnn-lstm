"""Load and clean the raw EGX 30 daily CSV (WP02).

The raw file is kept untouched: text values such as ``"52,557.63"``,
``"496.94M"`` and ``"1.12%"`` are converted only by :func:`clean`.
"""

from __future__ import annotations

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
NUMERIC_COLUMNS: tuple[str, ...] = ("Price", "Open", "High", "Low")


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read the CSV as text, dropping the BOM and keeping every column as str."""
    return pd.read_csv(
        path,
        encoding="utf-8-sig",
        dtype=str,
        keep_default_na=False,
    )


def _parse_dates(series: pd.Series) -> pd.Series:
    """Parse MM/DD/YYYY dates, raising ValueError on any unparseable value."""
    try:
        return pd.to_datetime(series, format="%m/%d/%Y", errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Unparseable value in 'Date': {exc}") from exc


def _parse_numbers(series: pd.Series) -> pd.Series:
    """Strip thousands commas and cast to float."""
    text = series.str.strip().str.replace(",", "", regex=False)
    return text.astype(float)


def _parse_percent(series: pd.Series) -> pd.Series:
    """Strip a trailing percent sign, returning percentage units (1.12 -> 1.12%)."""
    text = series.str.strip().str.removesuffix("%")
    return text.astype(float)


def _parse_volume(series: pd.Series) -> pd.Series:
    """Convert K/M/B volume suffixes to millions; blanks become NaN."""
    text = series.str.strip()
    text = text.where(text != "")
    suffix = text.str[-1].str.upper()
    has_suffix = suffix.isin(("K", "M", "B"))
    numbers = pd.to_numeric(text.where(~has_suffix, text.str[:-1]), errors="raise")

    factors = pd.Series(1.0, index=text.index)
    factors = factors.mask(suffix == "K", 1e-3)
    factors = factors.mask(suffix == "M", 1.0)
    factors = factors.mask(suffix == "B", 1e3)
    return (numbers * factors).astype(float)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Return an ascending, numeric, uniquely dated frame in the canonical order."""
    missing = [column for column in COLUMNS if column not in raw.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    frame = raw.copy()

    frame["Date"] = _parse_dates(frame["Date"])
    frame = frame.sort_values("Date", kind="mergesort").reset_index(drop=True)

    dates = frame["Date"]
    if not dates.is_unique:
        duplicates = dates[dates.duplicated()].dt.strftime("%m/%d/%Y").tolist()
        raise ValueError(f"Duplicate dates after sorting: {duplicates}")
    if not dates.is_monotonic_increasing:
        raise ValueError("Dates are not strictly increasing after sorting")

    for column in NUMERIC_COLUMNS:
        frame[column] = _parse_numbers(frame[column])
    frame["Change %"] = _parse_percent(frame["Change %"])

    volume = _parse_volume(frame["Vol."])
    if pd.isna(volume.iloc[0]):
        raise ValueError("First row has no volume; cannot forward-fill from a prior day")
    # Fill from the previous day only: no backfill, no future information.
    frame["Vol."] = volume.ffill()

    return frame.loc[:, COLUMNS].reset_index(drop=True)
