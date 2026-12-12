"""Tests for scripts/fetch_paper_indices.py (no network, no FinanceDataReader)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.loading import clean, load_raw

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "fetch_paper_indices.py"


def _load_fetch_module():
    spec = importlib.util.spec_from_file_location("fetch_paper_indices", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fetch_paper = _load_fetch_module()
DATASETS = fetch_paper.DATASETS


def _synthetic_ohlcv() -> pd.DataFrame:
    """Five ascending business days; the oldest row has zero volume."""
    dates = pd.bdate_range("2024-01-01", periods=5)
    return pd.DataFrame(
        {
            "Open": [10_000.0, 10_900.0, 12_000.0, 12_150.0, 11_900.0],
            "High": [10_100.0, 11_100.0, 12_200.0, 12_200.0, 12_700.0],
            "Low": [9_900.0, 10_800.0, 11_900.0, 11_950.0, 11_800.0],
            "Close": [10_000.0, 11_000.0, 12_100.0, 12_000.0, 12_600.0],
            "Volume": [0.0, 1_500_000.0, 2_000_000.0, np.nan, 3_000_000.0],
        },
        index=dates,
    )


def test_build_csv_frame_drops_leading_zero_volume_rows():
    frame, dropped = fetch_paper.build_csv_frame(_synthetic_ohlcv())

    assert dropped == 1
    assert len(frame) == 4

    # The first kept day is 2024-01-02; its change must come from the dropped
    # 2024-01-01 close (10,000 -> 11,000 = +10.00%), not from the next day.
    first_kept = frame.loc[frame["Date"] == "01/02/2024"].iloc[0]
    assert first_kept["Price"] == "11000.00"
    assert first_kept["Change %"] == "10.00%"
    assert float(first_kept["Change %"].removesuffix("%")) == pytest.approx(10.0)


def test_build_csv_frame_formats_values_and_newest_first():
    frame, _ = fetch_paper.build_csv_frame(_synthetic_ohlcv())

    assert frame["Date"].tolist() == [
        "01/05/2024",
        "01/04/2024",
        "01/03/2024",
        "01/02/2024",
    ]

    by_date = frame.set_index("Date")
    assert by_date.loc["01/02/2024", "Vol."] == "1.50M"
    assert by_date.loc["01/03/2024", "Vol."] == "2.00M"
    assert by_date.loc["01/05/2024", "Vol."] == "3.00M"
    assert by_date.loc["01/04/2024", "Vol."] == ""  # interior blank is preserved

    for column in ("Price", "Open", "High", "Low"):
        assert all("," not in value for value in frame[column])
    assert by_date.loc["01/02/2024", "Price"] == "11000.00"
    assert by_date.loc["01/03/2024", "Change %"] == "10.00%"

    with pytest.raises(ValueError):
        fetch_paper.build_csv_frame(_synthetic_ohlcv().assign(Volume=0.0))


def test_build_csv_frame_drops_missing_ohlc_placeholder_rows():
    raw = _synthetic_ohlcv()
    raw.loc[pd.Timestamp("2024-01-03"), ["Open", "High", "Low", "Close", "Volume"]] = np.nan

    frame, dropped = fetch_paper.build_csv_frame(raw)

    assert dropped == 1
    assert "01/03/2024" not in frame["Date"].tolist()
    by_date = frame.set_index("Date")
    # Change for Jan 4 is measured from Jan 2, the previous valid trading day.
    assert by_date.loc["01/04/2024", "Change %"] == "9.09%"


def test_write_csv_round_trips_through_the_loader(tmp_path):
    frame, _ = fetch_paper.build_csv_frame(_synthetic_ohlcv())
    path = fetch_paper.write_csv(frame, tmp_path / "synthetic.csv")

    text = path.read_text(encoding="utf-8")
    assert text.splitlines()[0] == '"Date","Price","Open","High","Low","Vol.","Change %"'

    raw = load_raw(path)
    assert list(raw.columns) == ["Date", "Price", "Open", "High", "Low", "Vol.", "Change %"]

    cleaned = clean(raw)
    assert len(cleaned) == 4
    assert cleaned["Date"].is_monotonic_increasing
    for column in ("Price", "Open", "High", "Low", "Change %"):
        assert cleaned[column].isna().sum() == 0, column


def test_dataset_table_matches_the_paper():
    expected = {
        "dax_long": ("GDAXI", "2014-10-24", "2019-12-31"),
        "dow_long": ("DJI", "2000-01-01", "2019-12-31"),
        "sp500_long": ("S&P500", "2000-01-01", "2019-12-31"),
        "dax_s1": ("GDAXI", "2017-01-01", "2019-12-31"),
        "dow_s1": ("DJI", "2017-01-01", "2019-12-31"),
        "sp500_s1": ("S&P500", "2017-01-01", "2019-12-31"),
        "dax_s2": ("GDAXI", "2019-01-01", "2021-12-31"),
        "dow_s2": ("DJI", "2019-01-01", "2021-12-31"),
        "sp500_s2": ("S&P500", "2019-01-01", "2021-12-31"),
    }

    assert set(DATASETS) == set(expected)
    assert len(DATASETS) == 9
    for key, (symbol, start, end) in expected.items():
        assert DATASETS[key]["symbol"] == symbol
        assert DATASETS[key]["start"] == start
        assert DATASETS[key]["end"] == end
