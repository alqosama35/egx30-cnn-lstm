"""Evaluation metrics for regression predictions (WP09).

The paper (Song & Choi 2023, Eq. 15-16) defines MSE and MAE; RMSE is the
square root of MSE, as required by the course.

Metrics are computed on whatever scale the caller passes in: the caller
decides whether to report on the original price scale or on the scaled scale
used for the paper comparison. This module never inverse-scales.

Numpy only; importing it must not pull in TensorFlow.

All functions accept 1-D array-like inputs of equal length and return Python
floats. A ``ValueError`` is raised for non-1-D inputs, length mismatches,
empty inputs, and any NaN or infinite value.
"""

from __future__ import annotations

import numpy as np

__all__ = ["mae", "mse", "rmse", "all_metrics"]


def _validate(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    """Return the inputs as validated 1-D float arrays or raise ValueError."""
    true = np.asarray(y_true, dtype=float)
    pred = np.asarray(y_pred, dtype=float)

    if true.ndim != 1 or pred.ndim != 1:
        raise ValueError(
            f"y_true and y_pred must be 1-D, got ndim {true.ndim} and {pred.ndim}"
        )
    if true.shape[0] != pred.shape[0]:
        raise ValueError(
            "y_true and y_pred must have the same length, "
            f"got {true.shape[0]} and {pred.shape[0]}"
        )
    if true.size == 0:
        raise ValueError("y_true and y_pred must not be empty")
    if not np.isfinite(true).all() or not np.isfinite(pred).all():
        raise ValueError("y_true and y_pred must contain only finite values")

    return true, pred


def mae(y_true, y_pred) -> float:
    """Mean absolute error: ``mean(|y_true - y_pred|)``."""
    true, pred = _validate(y_true, y_pred)
    return float(np.mean(np.abs(true - pred)))


def mse(y_true, y_pred) -> float:
    """Mean squared error: ``mean((y_true - y_pred) ** 2)``."""
    true, pred = _validate(y_true, y_pred)
    diff = true - pred
    return float(np.mean(diff * diff))


def rmse(y_true, y_pred) -> float:
    """Root mean squared error: ``sqrt(mse(y_true, y_pred))``."""
    return float(np.sqrt(mse(y_true, y_pred)))


def all_metrics(y_true, y_pred) -> dict:
    """Return ``{"MAE": ..., "MSE": ..., "RMSE": ...}`` as Python floats."""
    return {
        "MAE": mae(y_true, y_pred),
        "MSE": mse(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
    }
