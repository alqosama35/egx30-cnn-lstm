"""Tests for WP02 data loading and cleaning."""

from pathlib import Path

import pandas as pd
import pytest

from src.data.loading import clean, load_raw

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "EGX_30_Historical_Data.csv"


def _synthetic_raw() -> pd.DataFrame:
    """A tiny newest-first frame shaped like the raw CSV."""
    return pd.DataFrame(
        {
            "Date": ["01/03/2024", "01/02/2024", "01/01/2024"],
            "Price": ["10,100.50", "10,000.25", "9,900.00"],
            "Open": ["10,000.25", "9,900.00", "9,850.00"],
            "High": ["10,150.00", "10,050.00", "9,950.00"],
            "Low": ["9,950.00", "9,880.00", "9,800.00"],
            "Vol.": ["496.94M", "2.25M", "3.00M"],
            "Change %": ["1.12%", "1.01%", "0.50%"],
        }
    )


def test_clean_converts_numbers_and_sorts_ascending():
    cleaned = clean(_synthetic_raw())

    assert list(cleaned.columns) == [
        "Date",
        "Price",
        "Open",
        "High",
        "Low",
        "Vol.",
        "Change %",
    ]
    assert pd.api.types.is_datetime64_any_dtype(cleaned["Date"])
    assert cleaned["Date"].dtype.kind == "M"
    assert cleaned["Date"].is_monotonic_increasing
    assert cleaned["Date"].tolist() == [
        pd.Timestamp("2024-01-01"),
        pd.Timestamp("2024-01-02"),
        pd.Timestamp("2024-01-03"),
    ]
    assert cleaned["Price"].tolist() == [9_900.00, 10_000.25, 10_100.50]
    assert list(cleaned.index) == [0, 1, 2]

    newest = cleaned.loc[cleaned["Date"] == pd.Timestamp("2024-01-03")].iloc[0]
    assert newest["Change %"] == pytest.approx(1.12)
    assert newest["Vol."] == pytest.approx(496.94)


def test_duplicate_dates_raise():
    frame = _synthetic_raw()
    frame = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)

    with pytest.raises(ValueError):
        clean(frame)


def test_missing_volume_in_first_row_raises():
    frame = _synthetic_raw()
    frame.loc[frame["Date"] == "01/01/2024", "Vol."] = ""

    with pytest.raises(ValueError):
        clean(frame)


def test_middle_missing_volume_is_forward_filled_not_backfilled():
    frame = _synthetic_raw()
    frame.loc[frame["Date"] == "01/02/2024", "Vol."] = ""

    cleaned = clean(frame)
    middle = cleaned.loc[cleaned["Date"] == pd.Timestamp("2024-01-02"), "Vol."].iloc[0]

    assert middle == pytest.approx(3.00)
    assert middle != pytest.approx(496.94)


def test_load_raw_keeps_text_and_drops_bom(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text(
        '\ufeff"Date","Price","Open","High","Low","Vol.","Change %"\n'
        '"01/02/2024","1,234.50","1,200.00","1,250.00","1,190.00","496.94M","1.12%"\n',
        encoding="utf-8",
    )

    raw = load_raw(path)

    assert list(raw.columns) == list(_synthetic_raw().columns)
    assert raw["Price"].iloc[0] == "1,234.50"
    assert raw["Vol."].iloc[0] == "496.94M"
    assert all(isinstance(value, str) for value in raw.iloc[0])


@pytest.mark.skipif(not RAW_PATH.exists(), reason=f"missing raw file: {RAW_PATH}")
def test_real_file_contract():
    raw = load_raw(RAW_PATH)
    assert int((raw["Vol."].str.strip() == "").sum()) == 9

    cleaned = clean(raw)

    assert len(cleaned) == 3001
    assert cleaned["Date"].min() == pd.Timestamp("2014-01-02")
    assert cleaned["Date"].max() == pd.Timestamp("2026-05-05")
    assert cleaned["Date"].is_monotonic_increasing
    assert cleaned["Date"].is_unique

    for column in ["Price", "Open", "High", "Low", "Change %", "Vol."]:
        assert cleaned[column].isna().sum() == 0, column

    tolerance = 1e-6
    outside = (
        (cleaned["Open"] < cleaned["Low"] - tolerance)
        | (cleaned["Open"] > cleaned["High"] + tolerance)
        | (cleaned["Price"] < cleaned["Low"] - tolerance)
        | (cleaned["Price"] > cleaned["High"] + tolerance)
    )
    assert int(outside.sum()) == 93
