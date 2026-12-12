"""Tests for WP05 MinMax scaling fitted on training rows only."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from src.config import Config
from src.data.features import build_features
from src.data.loading import clean, load_raw
from src.data.scaling import FeatureScaler
from src.data.windows import make_windows, split_indices

RAW_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "EGX_30_Historical_Data.csv"


def _train_data() -> tuple[np.ndarray, np.ndarray]:
    """Three training rows and two feature columns with known bounds."""
    x = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    y = np.array([100.0, 150.0, 200.0])
    return x, y


def test_train_columns_span_zero_to_one():
    x, y = _train_data()
    scaler = FeatureScaler().fit(x, y)
    scaled = scaler.transform(x)

    assert scaled.shape == x.shape
    assert scaled.dtype == np.float64
    np.testing.assert_allclose(scaled.min(axis=0), [0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(scaled.max(axis=0), [1.0, 1.0], atol=1e-12)
    # Middle row of the first column: (5 - 0) / (10 - 0).
    assert scaled[1, 0] == pytest.approx(0.5)


def test_values_outside_training_range_are_not_clipped():
    x, y = _train_data()
    scaler = FeatureScaler().fit(x, y)

    outside = np.array([[15.0, 40.0], [-5.0, 0.0]])
    scaled = scaler.transform(outside)

    # Above the train max: (15 - 0) / 10 = 1.5, (40 - 10) / 20 = 1.5.
    assert scaled[0, 0] > 1.0
    assert scaled[0, 1] > 1.0
    # Below the train min: (-5 - 0) / 10 = -0.5, (0 - 10) / 20 = -0.5.
    assert scaled[1, 0] < 0.0
    assert scaled[1, 1] < 0.0
    np.testing.assert_allclose(scaled, [[1.5, 1.5], [-0.5, -0.5]])


def test_transform_3d_matches_2d_and_keeps_shape():
    x, y = _train_data()
    scaler = FeatureScaler().fit(x, y)

    windows = np.array(
        [
            [[0.0, 10.0], [5.0, 20.0]],
            [[10.0, 30.0], [15.0, 40.0]],
        ]
    )
    assert windows.shape == (2, 2, 2)

    scaled = scaler.transform(windows)

    assert scaled.shape == windows.shape
    assert scaled.dtype == np.float64
    flat_expected = scaler.transform(windows.reshape(-1, windows.shape[-1]))
    np.testing.assert_array_equal(scaled.reshape(-1, windows.shape[-1]), flat_expected)
    np.testing.assert_allclose(scaled[1, 1], [1.5, 1.5])


def test_target_transform_and_inverse_round_trip():
    x, y = _train_data()
    scaler = FeatureScaler().fit(x, y)

    scaled = scaler.transform_target(y)
    np.testing.assert_allclose(scaled, [0.0, 0.5, 1.0], atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_target(scaled), y, atol=1e-9)

    # Values outside the training target range are scaled but not clipped.
    outside = np.array([50.0, 250.0, 123.25])
    scaled_outside = scaler.transform_target(outside)
    assert scaled_outside[0] < 0.0
    assert scaled_outside[1] > 1.0
    np.testing.assert_allclose(scaled_outside, [-0.5, 1.5, 0.2325], atol=1e-12)
    np.testing.assert_allclose(
        scaler.inverse_target(scaled_outside), outside, atol=1e-9
    )


def test_fit_raises_on_empty_input():
    with pytest.raises(ValueError, match="empty"):
        FeatureScaler().fit(np.empty((0, 2)), np.empty((0,)))


def test_fit_raises_on_constant_feature_column():
    x = np.array([[0.0, 5.0], [1.0, 5.0], [2.0, 5.0]])
    y = np.array([1.0, 2.0, 3.0])

    with pytest.raises(ValueError, match="Constant feature"):
        FeatureScaler().fit(x, y)


def test_to_dict_from_dict_round_trip_is_identical():
    x, y = _train_data()
    scaler = FeatureScaler().fit(x, y)

    # Must survive a JSON round trip, as the runner saves it to scaler.json.
    restored = FeatureScaler.from_dict(json.loads(json.dumps(scaler.to_dict())))

    probe = np.array([[2.5, 17.5], [12.0, 35.0], [-3.0, 0.0]])
    np.testing.assert_array_equal(restored.transform(probe), scaler.transform(probe))
    np.testing.assert_array_equal(
        restored.transform_target(y), scaler.transform_target(y)
    )
    np.testing.assert_array_equal(
        restored.inverse_target(scaler.transform_target(y)),
        scaler.inverse_target(scaler.transform_target(y)),
    )


def test_fit_uses_only_the_training_slice():
    x_train, y_train = _train_data()
    # Later "validation/test" rows lie far outside every training bound.
    x_full = np.vstack([x_train, [[100.0, 1000.0], [-50.0, -100.0]]])

    scaler = FeatureScaler().fit(x_train, y_train)
    params = scaler.to_dict()

    # The stored bounds are the training slice's, not the full array's.
    np.testing.assert_allclose(params["feature_min"], x_train.min(axis=0))
    np.testing.assert_allclose(params["feature_max"], x_train.max(axis=0))
    assert params["feature_max"][0] == 10.0
    assert params["feature_max"][1] == 30.0

    scaled_full = scaler.transform(x_full)
    assert scaled_full.max() > 1.0
    assert scaled_full.min() < 0.0


@pytest.mark.skipif(not RAW_PATH.exists(), reason=f"missing raw file: {RAW_PATH}")
def test_real_data_train_only_scaling():
    cleaned = clean(load_raw(RAW_PATH))
    cfg = Config()
    x, y, _ = build_features(cleaned, cfg.features)

    m = 5
    xw, yw, _ = make_windows(x, y, m)
    splits = split_indices(len(xw), cfg.train_frac, cfg.val_frac_of_train)
    train_pos, test_pos = splits["train"], splits["test"]

    # Fit on training window samples only; validation/test are never passed in.
    scaler = FeatureScaler().fit(xw[train_pos], yw[train_pos])

    train_scaled = scaler.transform(xw[train_pos])
    assert np.all(train_scaled >= 0.0)
    assert np.all(train_scaled <= 1.0)
    # Fitting on exactly these rows makes every feature reach 0 and 1.
    np.testing.assert_allclose(train_scaled.min(axis=(0, 1)), 0.0, atol=1e-12)
    np.testing.assert_allclose(train_scaled.max(axis=(0, 1)), 1.0, atol=1e-12)

    test_scaled = scaler.transform(xw[test_pos])
    assert test_scaled.max() > 1.0 or test_scaled.min() < 0.0
