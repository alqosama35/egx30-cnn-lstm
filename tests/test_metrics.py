"""Tests for the WP09 evaluation metrics."""

import math

import numpy as np
import pytest

from src.evaluation.metrics import all_metrics, mae, mse, rmse


def test_hand_computed_example():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [1.0, 2.0, 5.0]

    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert mse(y_true, y_pred) == pytest.approx(4.0 / 3.0, abs=1e-12)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(4.0 / 3.0), abs=1e-12)


def test_hand_computed_numpy_arrays():
    y_true = np.array([1.0, 2.0, 3.0])
    y_pred = np.array([1.0, 2.0, 5.0])

    assert mae(y_true, y_pred) == pytest.approx(2.0 / 3.0, abs=1e-12)
    assert mse(y_true, y_pred) == pytest.approx(4.0 / 3.0, abs=1e-12)
    assert rmse(y_true, y_pred) == pytest.approx(math.sqrt(4.0 / 3.0), abs=1e-12)


def test_all_metrics_keys_and_consistency():
    y_true = [1.0, 2.0, 3.0, 10.0]
    y_pred = [1.5, 1.0, 4.0, 8.0]

    result = all_metrics(y_true, y_pred)

    assert set(result) == {"MAE", "MSE", "RMSE"}
    assert result["MAE"] == mae(y_true, y_pred)
    assert result["MSE"] == mse(y_true, y_pred)
    assert result["RMSE"] == rmse(y_true, y_pred)


def test_perfect_prediction_is_zero():
    y = np.array([0.0, 1.25, -3.5, 42.0])

    assert mae(y, y) == 0.0
    assert mse(y, y) == 0.0
    assert rmse(y, y) == 0.0
    assert all_metrics(y, y) == {"MAE": 0.0, "MSE": 0.0, "RMSE": 0.0}


def test_rmse_equals_sqrt_of_mse_exactly():
    y_true = np.array([0.0, 1.0, 5.0, 2.5, -1.0])
    y_pred = np.array([0.5, 0.0, 4.0, 4.0, 1.5])

    assert rmse(y_true, y_pred) == math.sqrt(mse(y_true, y_pred))


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        mse([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0])


def test_empty_input_raises():
    with pytest.raises(ValueError):
        mae([], [])
    with pytest.raises(ValueError):
        mse(np.array([]), np.array([]))
    with pytest.raises(ValueError):
        rmse([], [])
    with pytest.raises(ValueError):
        all_metrics([], [])


def test_nan_raises():
    with pytest.raises(ValueError):
        mae([1.0, np.nan], [1.0, 2.0])
    with pytest.raises(ValueError):
        mse([1.0, 2.0], [np.nan, 2.0])
    with pytest.raises(ValueError):
        rmse([1.0, np.nan], [1.0, 2.0])


def test_infinite_raises():
    with pytest.raises(ValueError):
        mae([1.0, np.inf], [1.0, 2.0])
    with pytest.raises(ValueError):
        mse([1.0, -np.inf], [1.0, 2.0])
    with pytest.raises(ValueError):
        rmse([1.0, 2.0], [1.0, np.inf])


def test_returns_python_floats():
    y_true = [1.0, 2.0, 3.0]
    y_pred = [2.0, 2.0, 2.0]

    assert isinstance(mae(y_true, y_pred), float)
    assert isinstance(mse(y_true, y_pred), float)
    assert isinstance(rmse(y_true, y_pred), float)
    for value in all_metrics(y_true, y_pred).values():
        assert isinstance(value, float)
