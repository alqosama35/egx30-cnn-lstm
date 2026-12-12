"""The training validation target must be scaled, like ``y_train``.

The model is trained on ``y_train`` (``scaler.transform_target``), so the
validation loss used for early stopping and checkpoint selection must compare
scaled outputs with the scaled validation target. ``y_val`` deliberately stays
on the raw price scale for the price-scale metrics.

Every test is offline and uses the synthetic CSV fixture; none reads the real
dataset, writes into ``results/`` or trains a model.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.config import Config
from src.run_experiment import (
    _build_clean_windows,
    _delta_targets,
    _prepare_train_val_data,
    _training_validation_target,
)

M = 5


def _cfg() -> Config:
    """Return a tiny config; data preparation only needs the split fractions."""
    return Config(window_candidates=(M,), batch_size=8, seeds=(0,))


def _prepare(make_csv, tmp_path, variant):
    """Prepare scaled train/validation data plus the unscaled series."""
    csv_path = make_csv(tmp_path / "synthetic.csv")
    cfg = _cfg()
    data = _prepare_train_val_data(csv_path, cfg, M, variant=variant)
    clean_df, split, _features, target = _build_clean_windows(csv_path, cfg, M)
    return data, clean_df, split, target


def _raw_val_target(clean_df, split, target, variant):
    """Return the validation target before scaling, on its training scale."""
    if variant == "delta":
        price = clean_df["Price"].to_numpy(dtype=np.float64)
        val_idx = np.asarray(split["val"]["idx"], dtype=np.intp)
        return _delta_targets(target, price)[val_idx]
    return np.asarray(split["val"]["yw"])


@pytest.mark.parametrize("variant", ["level", "delta"])
def test_y_val_scaled_is_on_the_training_scale(make_csv, tmp_path, variant):
    data, clean_df, split, target = _prepare(make_csv, tmp_path, variant)

    raw_val_target = _raw_val_target(clean_df, split, target, variant)
    expected = data["scaler"].transform_target(raw_val_target)

    # Exactly the scaler applied to the validation target, like ``y_train``.
    np.testing.assert_allclose(data["y_val_scaled"], expected)

    # The synthetic prices are in the thousands, so this can only be true for
    # a scaled target (the bug passed price levels here).
    assert np.all(data["y_val_scaled"] >= -1.5)
    assert np.all(data["y_val_scaled"] <= 1.5)

    # Same scale as the training target, not the raw price level.
    assert np.all(np.abs(data["y_train"]) < 5.0)
    if variant == "level":
        assert np.all(data["y_train"] >= 0.0)
        assert np.all(data["y_train"] <= 1.0)
    assert not np.allclose(data["y_val_scaled"], data["y_val"])


@pytest.mark.parametrize("variant", ["level", "delta"])
def test_training_validation_target_returns_y_val_scaled(
    make_csv, tmp_path, variant
):
    data, _clean_df, _split, _target = _prepare(make_csv, tmp_path, variant)

    returned = _training_validation_target(data)

    np.testing.assert_array_equal(returned, data["y_val_scaled"])
    assert returned is data["y_val_scaled"]
    assert not np.allclose(returned, data["y_val"])


@pytest.mark.parametrize("variant", ["level", "delta"])
def test_price_scale_y_val_stays_raw_prices(make_csv, tmp_path, variant):
    data, _clean_df, split, _target = _prepare(make_csv, tmp_path, variant)

    # ``y_val`` is unchanged: the raw next-day close for every validation row.
    np.testing.assert_allclose(data["y_val"], np.asarray(split["val"]["yw"]))
    assert np.all(data["y_val"] > 1_000.0)
    assert np.all(data["y_val"] < 100_000.0)
