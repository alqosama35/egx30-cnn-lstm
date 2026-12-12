"""MinMax scaling fitted on the training segment only (WP05).

The scaler is fitted on the training rows only (decision D3 / deviation D-05):
validation and test rows are transformed with the training statistics and are
never seen by :meth:`FeatureScaler.fit`. Values outside the training range are
intentionally **not** clipped, so a test value above the training maximum maps
above 1 and one below the training minimum maps below 0.

The next-day close target is not one of the input features, so it is fitted
separately from ``y_train`` and inverted with its own training min/max. Only
numpy and scikit-learn are used; TensorFlow is intentionally not imported.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.preprocessing import MinMaxScaler

FEATURE_RANGE: tuple[float, float] = (0.0, 1.0)


def _scaler_from_bounds(mins: np.ndarray, maxs: np.ndarray) -> MinMaxScaler:
    """Rebuild a fitted ``MinMaxScaler`` from stored per-column bounds.

    ``to_dict`` persists only the bounds, so this restores the attributes that
    ``MinMaxScaler.transform`` needs without refitting on any data.
    """
    mins = np.asarray(mins, dtype=np.float64)
    maxs = np.asarray(maxs, dtype=np.float64)
    data_range = maxs - mins

    scaler = MinMaxScaler(feature_range=FEATURE_RANGE)
    scaler.data_min_ = mins.copy()
    scaler.data_max_ = maxs.copy()
    scaler.data_range_ = data_range
    scaler.scale_ = (FEATURE_RANGE[1] - FEATURE_RANGE[0]) / data_range
    scaler.min_ = FEATURE_RANGE[0] - mins * scaler.scale_
    scaler.n_features_in_ = mins.size
    return scaler


class FeatureScaler:
    """Per-feature MinMax scaler plus a separately fitted target scaler.

    Fit with :meth:`fit` on the training samples only::

        scaler = FeatureScaler().fit(X_train, y_train)
        X_train_scaled = scaler.transform(X_train)
        X_test_scaled = scaler.transform(X_test)       # uses train statistics
        y_train_scaled = scaler.transform_target(y_train)

    :meth:`inverse_target` maps predictions back to price units with the
    training target min/max.
    """

    def __init__(self) -> None:
        self._features: MinMaxScaler | None = None
        self._target: MinMaxScaler | None = None

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "FeatureScaler":
        """Fit feature and target statistics from training samples only.

        ``X_train`` may be ``(n, F)`` rows or ``(N, m, F)`` window samples; in
        both cases ``y_train`` has one target per sample. Feature min/max are
        computed over all training rows, never over validation or test rows.
        """
        X = np.asarray(X_train, dtype=np.float64)
        y = np.asarray(y_train, dtype=np.float64)

        if X.ndim not in (2, 3):
            raise ValueError(
                f"X_train must be 2-D (n, F) or 3-D (N, m, F); got shape {X.shape}"
            )
        if y.ndim != 1:
            raise ValueError(f"y_train must be 1-D (n,); got shape {y.shape}")
        if X.shape[0] == 0 or y.size == 0:
            raise ValueError("Cannot fit FeatureScaler on an empty array")
        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X_train and y_train length mismatch: {X.shape[0]} != {y.shape[0]}"
            )
        if X.shape[-1] == 0:
            raise ValueError("X_train must have at least one feature column")

        rows = X.reshape(-1, X.shape[-1])
        feature_min = rows.min(axis=0)
        feature_max = rows.max(axis=0)
        constant = np.flatnonzero(feature_max == feature_min)
        if constant.size:
            raise ValueError(
                "Constant feature column(s) cannot be MinMax-scaled: "
                f"indices {constant.tolist()}"
            )
        if y.max() == y.min():
            raise ValueError("Constant target cannot be MinMax-scaled")

        self._features = MinMaxScaler(feature_range=FEATURE_RANGE).fit(rows)
        self._target = MinMaxScaler(feature_range=FEATURE_RANGE).fit(
            y.reshape(-1, 1)
        )
        return self

    def _require_fitted(self) -> tuple[MinMaxScaler, MinMaxScaler]:
        if self._features is None or self._target is None:
            raise RuntimeError("FeatureScaler is not fitted; call fit() first")
        return self._features, self._target

    def transform(self, X: np.ndarray) -> np.ndarray:
        """Scale features with the training statistics; no clipping.

        Accepts ``(n, F)`` and ``(N, m, F)`` arrays and always returns
        ``float64`` with the input shape.
        """
        feature_scaler, _ = self._require_fitted()
        array = np.asarray(X, dtype=np.float64)

        if array.ndim not in (2, 3):
            raise ValueError(
                f"X must be 2-D (n, F) or 3-D (N, m, F); got shape {array.shape}"
            )
        if array.shape[-1] != feature_scaler.n_features_in_:
            raise ValueError(
                f"Expected {feature_scaler.n_features_in_} features on the last "
                f"axis; got {array.shape[-1]}"
            )

        flat = array.reshape(-1, array.shape[-1])
        scaled = feature_scaler.transform(flat)
        return np.ascontiguousarray(scaled.reshape(array.shape), dtype=np.float64)

    def transform_target(self, y: np.ndarray) -> np.ndarray:
        """Scale target values with the training target min/max; no clipping."""
        _, target_scaler = self._require_fitted()
        array = np.asarray(y, dtype=np.float64)

        if array.ndim != 1:
            raise ValueError(f"y must be 1-D (n,); got shape {array.shape}")

        scaled = target_scaler.transform(array.reshape(-1, 1)).reshape(-1)
        return scaled.astype(np.float64, copy=False)

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Map scaled target values back to price units using training stats."""
        _, target_scaler = self._require_fitted()
        array = np.asarray(y_scaled, dtype=np.float64)

        if array.ndim != 1:
            raise ValueError(f"y_scaled must be 1-D (n,); got shape {array.shape}")

        original = target_scaler.inverse_transform(array.reshape(-1, 1)).reshape(-1)
        return original.astype(np.float64, copy=False)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scaler parameters."""
        feature_scaler, target_scaler = self._require_fitted()
        return {
            "feature_min": [float(value) for value in feature_scaler.data_min_],
            "feature_max": [float(value) for value in feature_scaler.data_max_],
            "target_min": float(target_scaler.data_min_[0]),
            "target_max": float(target_scaler.data_max_[0]),
            "feature_range": [float(value) for value in FEATURE_RANGE],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "FeatureScaler":
        """Rebuild a fitted scaler from :meth:`to_dict` output."""
        try:
            feature_min = np.asarray(d["feature_min"], dtype=np.float64)
            feature_max = np.asarray(d["feature_max"], dtype=np.float64)
            target_min = float(d["target_min"])
            target_max = float(d["target_max"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid FeatureScaler dict: {exc}") from exc

        if feature_min.ndim != 1 or feature_min.size == 0:
            raise ValueError("feature_min must be a non-empty 1-D list")
        if feature_min.shape != feature_max.shape:
            raise ValueError("feature_min and feature_max must have equal length")
        if not np.all(feature_max > feature_min):
            raise ValueError("Every feature_max must be greater than its feature_min")
        if not target_max > target_min:
            raise ValueError("target_max must be greater than target_min")

        scaler = cls()
        scaler._features = _scaler_from_bounds(feature_min, feature_max)
        scaler._target = _scaler_from_bounds(
            np.array([target_min]), np.array([target_max])
        )
        return scaler
