"""Tests for WP03 feature building."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config
from src.data.features import build_features
from src.data.loading import clean, load_raw

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "EGX_30_Historical_Data.csv"


def _frame() -> pd.DataFrame:
    """Five ascending rows with hand-checkable values."""
    return pd.DataFrame(
        {
            "Date": pd.date_range("2024-01-01", periods=5, freq="D"),
            "Price": [100.0, 101.0, 103.0, 102.0, 104.0],
            "Open": [99.0, 100.5, 102.0, 101.0, 103.0],
            "High": [101.0, 102.0, 105.0, 103.0, 106.0],
            "Low": [98.0, 99.0, 101.0, 100.0, 102.0],
            "Vol.": [10.0, 11.0, 12.0, 13.0, 14.0],
            "Change %": [1.0, 1.0, 1.98, -0.97, 1.96],
        }
    )


def test_medium_is_high_plus_low_over_two():
    frame = _frame()
    x, _, _ = build_features(frame, ("Medium",))

    # Row 0: (101 + 98) / 2, row 2: (105 + 101) / 2.
    assert x[0, 0] == pytest.approx(99.5)
    assert x[2, 0] == pytest.approx(103.0)


def test_column_order_follows_features_argument():
    frame = _frame()
    x, _, _ = build_features(frame, ("Medium", "Open"))

    expected_medium = ((frame["High"] + frame["Low"]) / 2.0).to_numpy()[:-1]
    expected_open = frame["Open"].to_numpy()[:-1]

    np.testing.assert_allclose(x[:, 0], expected_medium)
    np.testing.assert_allclose(x[:, 1], expected_open)

    reversed_x, _, _ = build_features(frame, ("Open", "Medium"))
    np.testing.assert_array_equal(reversed_x[:, 0], x[:, 1])
    np.testing.assert_array_equal(reversed_x[:, 1], x[:, 0])


def test_target_is_next_row_price_and_shapes_and_dates_align():
    frame = _frame()
    features = ("Open", "High", "Low", "Medium", "Vol.", "Change %")
    x, y, dates = build_features(frame, features)

    n = len(frame) - 1
    assert x.shape == (n, len(features))
    assert y.shape == (n,)
    assert x.dtype == np.float64
    assert y.dtype == np.float64

    for k in range(n):
        assert y[k] == pytest.approx(frame["Price"].iloc[k + 1])

    assert isinstance(dates, pd.DatetimeIndex)
    assert len(dates) == n
    assert list(dates) == list(frame["Date"].iloc[:-1])
    assert dates[0] == pd.Timestamp("2024-01-01")
    assert dates[-1] == pd.Timestamp("2024-01-04")


def test_features_at_t_do_not_use_row_t_plus_one():
    features = ("Open", "High", "Low", "Medium", "Vol.", "Change %")
    base_x, base_y, _ = build_features(_frame(), features)

    perturbed = _frame()
    row = 2  # the source of the target at row 1
    perturbed.loc[row, "Price"] += 1000.0
    perturbed.loc[row, "Open"] += 1000.0
    perturbed.loc[row, "High"] += 1000.0
    perturbed.loc[row, "Low"] -= 1000.0
    perturbed.loc[row, "Vol."] += 1000.0
    perturbed.loc[row, "Change %"] += 1000.0
    new_x, new_y, _ = build_features(perturbed, features)

    # Rows 0 and 1 are unaffected by the next row's values.
    np.testing.assert_array_equal(new_x[:2], base_x[:2])
    # The perturbed row does feed the row-2 features (sanity check).
    assert not np.array_equal(new_x[2], base_x[2])
    # ... but the target at row 1 is Price at row 2, so it changes.
    assert new_y[1] == pytest.approx(base_y[1] + 1000.0)


def test_unknown_feature_raises_value_error():
    with pytest.raises(ValueError, match="Unknown feature"):
        build_features(_frame(), ("Open", "Close"))


@pytest.mark.skipif(not RAW_PATH.exists(), reason=f"missing raw file: {RAW_PATH}")
def test_real_data_contract():
    cleaned = clean(load_raw(RAW_PATH))
    features = Config().features
    x, y, dates = build_features(cleaned, features)

    assert x.shape == (3000, 6)
    assert y.shape == (3000,)
    assert dates[0] == pd.Timestamp("2014-01-02")
    assert dates[-1] == pd.Timestamp("2026-05-04")
    assert len(dates) == 3000
    assert not np.isnan(x).any()
    assert not np.isnan(y).any()
