"""MinMax scaling fitted on the training segment only (WP05).

The scaler is fitted on the training rows only (decision D3 / deviation D-05):
validation and test rows are transformed with the training statistics and are
never seen by :meth:`FeatureScaler.fit`. Values outside the training range are
intentionally **not** clipped, so a test value above the training maximum maps
above 1 and one below the training minimum maps below 0.

The next-day close target is not one of the input features, so it is fitted
separately from ``y_train`` and inverted with its own training min/max. Only
numpy and scikit-learn are used; TensorFlow is intentionally not imported.

Target modes
------------
``level`` (default) keeps the original behaviour: the target is the next-day
close and both transform and inverse use the training price min/max.

``delta`` (WP-D bonus) trains on the next-day change
``Price[t + 1] - Price[t]``. The delta is scaled by the training delta standard
deviation, ``delta_scaled = delta / delta_std`` (no shift), so the stored scale
is train-only. The price-level min/max cap is still fitted and persisted: it is
the *same* train price scaler the original model uses, and it defines the
scaled-scale metrics of the delta variant (risk R8). ``inverse_target`` for
``delta`` returns delta units; add the close known at prediction time to obtain
a price, or use :meth:`FeatureScaler.reconstruct_price`.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.preprocessing import MinMaxScaler

FEATURE_RANGE: tuple[float, float] = (0.0, 1.0)
TARGET_MODES: tuple[str, ...] = ("level", "delta")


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
    training target min/max (``level``) or to delta units (``delta``).
    """

    def __init__(self, target_mode: str = "level") -> None:
        if target_mode not in TARGET_MODES:
            raise ValueError(
                f"target_mode must be one of {TARGET_MODES}; got {target_mode!r}"
            )
        self.target_mode = target_mode
        self._features: MinMaxScaler | None = None
        self._target: MinMaxScaler | None = None
        self._delta_std: float | None = None

    @staticmethod
    def _validate_fit_inputs(
        X_train: np.ndarray, y_train: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Validate and return the feature and price-target arrays."""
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
        return X, y

    def _fit_feature_and_price(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit the feature scaler and the price-level target scaler."""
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

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> "FeatureScaler":
        """Fit feature and price-target statistics from training samples only.

        ``X_train`` may be ``(n, F)`` rows or ``(N, m, F)`` window samples; in
        both cases ``y_train`` has one target per sample. Feature min/max are
        computed over all training rows, never over validation or test rows.

        This is the original ``level`` target path and is unchanged.
        """
        X, y = self._validate_fit_inputs(X_train, y_train)
        self._fit_feature_and_price(X, y)
        self.target_mode = "level"
        self._delta_std = None
        return self

    def fit_delta(
        self,
        X_train: np.ndarray,
        y_price_train: np.ndarray,
        delta_train: np.ndarray,
    ) -> "FeatureScaler":
        """Fit the delta-target scaler from training samples only.

        Features and the price-level target scaler are fitted exactly as in
        :meth:`fit` (so the scaled-scale comparison uses the same train price
        min/max as the original model). The delta scaler stores only the
        training delta standard deviation; ``delta_scaled = delta / std``.
        """
        X, y_price = self._validate_fit_inputs(X_train, y_price_train)
        delta = np.asarray(delta_train, dtype=np.float64)

        if delta.ndim != 1:
            raise ValueError(f"delta_train must be 1-D (n,); got shape {delta.shape}")
        if delta.shape[0] != X.shape[0]:
            raise ValueError(
                "delta_train and X_train length mismatch: "
                f"{delta.shape[0]} != {X.shape[0]}"
            )
        if not np.isfinite(delta).all():
            raise ValueError("delta_train must contain only finite values")

        delta_std = float(np.std(delta))
        if not np.isfinite(delta_std) or delta_std == 0.0:
            raise ValueError("Constant delta target cannot be scaled (std is zero)")

        self._fit_feature_and_price(X, y_price)
        self.target_mode = "delta"
        self._delta_std = delta_std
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
        """Scale target values with the training statistics; no clipping.

        ``level``: price min/max. ``delta``: divide by the training delta std.
        """
        array = np.asarray(y, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"y must be 1-D (n,); got shape {array.shape}")

        if self.target_mode == "delta":
            self._require_fitted()
            if self._delta_std is None:
                raise RuntimeError("Delta scaler is not fitted; call fit_delta()")
            return (array / self._delta_std).astype(np.float64, copy=False)

        _, target_scaler = self._require_fitted()
        scaled = target_scaler.transform(array.reshape(-1, 1)).reshape(-1)
        return scaled.astype(np.float64, copy=False)

    def inverse_target(self, y_scaled: np.ndarray) -> np.ndarray:
        """Map scaled targets back to target units using training statistics.

        ``level`` returns prices; ``delta`` returns changes (add the last known
        close to obtain a price, or call :meth:`reconstruct_price`).
        """
        array = np.asarray(y_scaled, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"y_scaled must be 1-D (n,); got shape {array.shape}")

        if self.target_mode == "delta":
            self._require_fitted()
            if self._delta_std is None:
                raise RuntimeError("Delta scaler is not fitted; call fit_delta()")
            return (array * self._delta_std).astype(np.float64, copy=False)

        _, target_scaler = self._require_fitted()
        original = target_scaler.inverse_transform(array.reshape(-1, 1)).reshape(-1)
        return original.astype(np.float64, copy=False)

    def transform_price(self, y: np.ndarray) -> np.ndarray:
        """Scale price levels with the train price min/max, regardless of mode.

        The delta variant uses this to compare reconstructed prices on the same
        train price scale as the original model (risk R8).
        """
        _, target_scaler = self._require_fitted()
        array = np.asarray(y, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"y must be 1-D (n,); got shape {array.shape}")
        scaled = target_scaler.transform(array.reshape(-1, 1)).reshape(-1)
        return scaled.astype(np.float64, copy=False)

    def reconstruct_price(
        self, y_scaled: np.ndarray, last_price: np.ndarray
    ) -> np.ndarray:
        """Map scaled predictions back to price units.

        For ``level`` this is just :meth:`inverse_target`. For ``delta`` the
        predicted change is added to ``last_price``: ``Price[t] + delta_hat``.
        """
        array = np.asarray(y_scaled, dtype=np.float64)
        if array.ndim != 1:
            raise ValueError(f"y_scaled must be 1-D (n,); got shape {array.shape}")

        if self.target_mode == "delta":
            last = np.asarray(last_price, dtype=np.float64)
            if last.ndim != 1 or last.shape[0] != array.shape[0]:
                raise ValueError(
                    "last_price must be 1-D with one value per prediction; "
                    f"got shape {last.shape} for {array.shape[0]} predictions"
                )
            return last + self.inverse_target(array)
        return self.inverse_target(array)

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable scaler parameters.

        The five original keys are unchanged for ``level``; ``delta`` adds
        ``target_mode`` and ``delta_std``. ``from_dict`` treats a missing
        ``target_mode`` as ``level`` so old run files still load.
        """
        feature_scaler, target_scaler = self._require_fitted()
        payload: dict[str, Any] = {
            "feature_min": [float(value) for value in feature_scaler.data_min_],
            "feature_max": [float(value) for value in feature_scaler.data_max_],
            "target_min": float(target_scaler.data_min_[0]),
            "target_max": float(target_scaler.data_max_[0]),
            "feature_range": [float(value) for value in FEATURE_RANGE],
        }
        if self.target_mode == "delta":
            if self._delta_std is None:
                raise RuntimeError("Delta scaler is not fitted; call fit_delta()")
            payload["target_mode"] = "delta"
            payload["delta_std"] = float(self._delta_std)
        return payload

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

        target_mode = str(d.get("target_mode", "level"))
        if target_mode not in TARGET_MODES:
            raise ValueError(
                f"target_mode must be one of {TARGET_MODES}; got {target_mode!r}"
            )

        if feature_min.ndim != 1 or feature_min.size == 0:
            raise ValueError("feature_min must be a non-empty 1-D list")
        if feature_min.shape != feature_max.shape:
            raise ValueError("feature_min and feature_max must have equal length")
        if not np.all(feature_max > feature_min):
            raise ValueError("Every feature_max must be greater than its feature_min")
        if not target_max > target_min:
            raise ValueError("target_max must be greater than target_min")

        scaler = cls(target_mode=target_mode)
        scaler._features = _scaler_from_bounds(feature_min, feature_max)
        scaler._target = _scaler_from_bounds(
            np.array([target_min]), np.array([target_max])
        )
        if target_mode == "delta":
            try:
                delta_std = float(d["delta_std"])
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid FeatureScaler dict for delta target: {exc}"
                ) from exc
            if not np.isfinite(delta_std) or delta_std <= 0.0:
                raise ValueError("delta_std must be a finite positive number")
            scaler._delta_std = delta_std
        return scaler
