"""Build the model feature matrix and the next-day target (WP03).

The canonical frame from :func:`src.data.loading.clean` is used as-is:
features are computed row by row (no rolling statistics) and the target at
row ``t`` is the close (``Price``) at row ``t + 1``. The last row therefore
has no target and is dropped. Scaling belongs to WP05 and is not done here.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Raw columns accepted directly as features; "Medium" is derived below.
FEATURE_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Vol.", "Change %")
MEDIUM = "Medium"
VALID_FEATURES: tuple[str, ...] = ("Open", "High", "Low", "Vol.", "Change %", MEDIUM)
TARGET_COLUMN = "Price"


def _feature_series(frame: pd.DataFrame, name: str) -> pd.Series:
    """Return one feature as a float64 series, computing Medium row-wise."""
    if name not in VALID_FEATURES:
        raise ValueError(
            f"Unknown feature {name!r}; valid names are {', '.join(VALID_FEATURES)}"
        )

    if name == MEDIUM:
        missing = [column for column in ("High", "Low") if column not in frame.columns]
        if missing:
            raise ValueError(f"Missing required column(s) for Medium: {missing}")
        high = frame["High"].astype("float64")
        low = frame["Low"].astype("float64")
        return (high + low) / 2.0

    if name not in frame.columns:
        raise ValueError(f"Feature {name!r} is missing from the clean frame")
    return frame[name].astype("float64")


def build_features(
    clean_df: pd.DataFrame, features: tuple[str, ...]
) -> tuple[np.ndarray, np.ndarray, pd.DatetimeIndex]:
    """Return ``(X, y, dates)`` for the requested features and next-day close.

    ``X`` has shape ``(N, F)`` with columns in the order of ``features``;
    ``y`` has shape ``(N,)`` and holds ``Price`` shifted by exactly one row
    (``y[t] = Price[t + 1]``). ``dates`` are the dates of the feature rows
    (row ``t``), aligned with ``X`` and ``y``. ``N = len(clean_df) - 1``.
    """
    features = tuple(features)
    if len(clean_df) == 0:
        raise ValueError("Cannot build features from an empty frame")
    if TARGET_COLUMN not in clean_df.columns:
        raise ValueError(f"Missing target column {TARGET_COLUMN!r}")

    columns = [_feature_series(clean_df, name).to_numpy(dtype=np.float64) for name in features]
    if columns:
        full_matrix = np.column_stack(columns)
    else:
        full_matrix = np.empty((len(clean_df), 0), dtype=np.float64)

    price = clean_df[TARGET_COLUMN].to_numpy(dtype=np.float64)

    # The last feature row has no next-day target, so drop it; y is shifted
    # forward by exactly one row. No future values enter X.
    x = np.ascontiguousarray(full_matrix[:-1], dtype=np.float64)
    y = np.ascontiguousarray(price[1:], dtype=np.float64)
    dates = pd.DatetimeIndex(clean_df["Date"].iloc[:-1])

    return x, y, dates
