"""Tests for WP04 windowing and the chronological split."""

from pathlib import Path

import numpy as np
import pytest

from src.config import Config
from src.data.features import build_features
from src.data.loading import clean, load_raw
from src.data.windows import chronological_split, make_windows, split_indices

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "EGX_30_Historical_Data.csv"


def _hand_data() -> tuple[np.ndarray, np.ndarray]:
    """Six rows and two features, with easily identifiable values."""
    x = np.arange(12, dtype=np.float64).reshape(6, 2)
    y = np.arange(100.0, 106.0, dtype=np.float64)
    return x, y


def test_make_windows_contract():
    x, y = _hand_data()
    m = 3
    xw, yw, idx = make_windows(x, y, m)

    assert xw.shape == (4, 3, 2)
    assert yw.shape == (4,)
    assert idx.shape == (4,)
    assert np.issubdtype(idx.dtype, np.integer)

    np.testing.assert_array_equal(idx, [2, 3, 4, 5])
    np.testing.assert_array_equal(xw[0], x[0:3])
    assert yw[0] == y[2]

    # Every window k is exactly rows t-m+1 .. t and its target is y[t].
    for k, t in enumerate(idx):
        np.testing.assert_array_equal(xw[k], x[t - m + 1 : t + 1])
        np.testing.assert_array_equal(xw[k, -1], x[t])
        assert yw[k] == y[t]


def test_make_windows_never_uses_rows_after_target():
    x, y = _hand_data()
    m = 3
    xw, _, idx = make_windows(x, y, m)

    for k, t in enumerate(idx):
        np.testing.assert_array_equal(xw[k], x[t - m + 1 : t + 1])
        # The last row of the window is the target row itself, never later.
        np.testing.assert_array_equal(xw[k, -1], x[t])


def test_make_windows_ignores_changes_after_target():
    x, y = _hand_data()
    m = 3
    base_xw, base_yw, idx = make_windows(x, y, m)

    for k, t in enumerate(idx):
        perturbed_x = x.copy()
        perturbed_y = y.copy()
        perturbed_x[t + 1 :] += 1000.0
        perturbed_y[t + 1 :] += 1000.0

        xw, yw, _ = make_windows(perturbed_x, perturbed_y, m)
        np.testing.assert_array_equal(xw[k], base_xw[k])
        assert yw[k] == base_yw[k]

    # The returned samples are copies, not views into the caller's arrays.
    x[0, 0] = -1.0
    y[2] = -1.0
    np.testing.assert_array_equal(base_xw[0], _hand_data()[0][0:3])
    assert base_yw[0] == _hand_data()[1][2]


def test_split_indices_default_counts_and_coverage():
    splits = split_indices(100, 0.8, 0.1)

    train, val, test = splits["train"], splits["val"], splits["test"]
    assert len(train) == 72
    assert len(val) == 8
    assert len(test) == 20

    np.testing.assert_array_equal(train, np.arange(0, 72))
    np.testing.assert_array_equal(val, np.arange(72, 80))
    np.testing.assert_array_equal(test, np.arange(80, 100))

    # Ordered, disjoint and covering range(100) exactly.
    assert train[-1] < val[0]
    assert val[-1] < test[0]
    assert len(np.intersect1d(train, val)) == 0
    assert len(np.intersect1d(train, test)) == 0
    assert len(np.intersect1d(val, test)) == 0
    np.testing.assert_array_equal(np.concatenate([train, val, test]), np.arange(100))


def test_split_indices_small_n_is_non_empty():
    splits = split_indices(10, 0.8, 0.1)

    train, val, test = splits["train"], splits["val"], splits["test"]
    assert len(train) > 0
    assert len(val) > 0
    assert len(test) > 0
    assert train[-1] < val[0]
    assert val[-1] < test[0]
    np.testing.assert_array_equal(np.concatenate([train, val, test]), np.arange(10))


def test_split_indices_raises_when_too_small():
    with pytest.raises(ValueError, match="too small"):
        split_indices(2, 0.8, 0.1)


@pytest.mark.skipif(not RAW_PATH.exists(), reason=f"missing raw file: {RAW_PATH}")
def test_real_data_windows_and_split():
    cleaned = clean(load_raw(RAW_PATH))
    cfg = Config()
    x, y, dates = build_features(cleaned, cfg.features)
    assert len(x) == 3000

    for m in (5, 21, 42):
        xw, yw, idx = make_windows(x, y, m)
        n_w = 3000 - (m - 1)

        assert xw.shape == (n_w, m, x.shape[1])
        assert yw.shape == (n_w,)
        assert idx.shape == (n_w,)
        np.testing.assert_array_equal(idx, np.arange(m - 1, 3000))

        split = chronological_split(xw, yw, idx, dates, cfg)
        train, val, test = split["train"], split["val"], split["test"]

        # Counts add up and match the arrays.
        assert sum(split["counts"].values()) == n_w
        for name, part in (("train", train), ("val", val), ("test", test)):
            assert split["counts"][name] == len(part["idx"])
            assert len(part["Xw"]) == len(part["yw"]) == len(part["idx"])

        # No overlap and full coverage of the window samples, in order.
        assert len(np.intersect1d(train["idx"], val["idx"])) == 0
        assert len(np.intersect1d(train["idx"], test["idx"])) == 0
        assert len(np.intersect1d(val["idx"], test["idx"])) == 0
        np.testing.assert_array_equal(
            np.concatenate([train["idx"], val["idx"], test["idx"]]), idx
        )

        # Strictly increasing boundary dates across the splits.
        train_start, train_end = split["boundaries"]["train"]
        val_start, val_end = split["boundaries"]["val"]
        test_start, test_end = split["boundaries"]["test"]
        assert train_start <= train_end < val_start <= val_end < test_start <= test_end
        np.testing.assert_array_equal(train["dates"], dates[train["idx"]])
        np.testing.assert_array_equal(val["dates"], dates[val["idx"]])
        np.testing.assert_array_equal(test["dates"], dates[test["idx"]])

        # About 72% train, 8% validation and 20% test (within one sample).
        assert abs(split["counts"]["train"] - 0.72 * n_w) <= 1
        assert abs(split["counts"]["test"] - 0.20 * n_w) <= 1
