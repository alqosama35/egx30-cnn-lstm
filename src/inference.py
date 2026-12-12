"""Load a saved run and predict price-scale values (WP-C).

This module is deliberately read-only: it loads the artifacts of a completed
run (``weights.keras``, ``scaler.json`` and ``run_info.json``), rebuilds the
chronological test windows from a raw CSV and maps predictions back to price
units with the **stored** scaler. It never trains, never fits a scaler, never
evaluates or prints metrics and never writes a file.

Only ``train``-scoped scalers are accepted. ``run_info.json`` files written
before the ``scaler_scope`` field existed are treated as train-only, which is
what the saved runs documented in ``docs/NEXT_PLAN.md`` are.

The test windows are rebuilt through
:func:`src.run_experiment._build_clean_windows` (read-only reuse) so the split,
feature order and date alignment are exactly those used by the experiment
runner. The test-stage evaluation path is never called.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import Config, default_config
from src.data.scaling import FeatureScaler
from src.run_experiment import _build_clean_windows

__all__ = ["load_run", "load_test_windows", "predict_price"]

#: Only train-only scaling is leakage-safe; ``all`` uses test-period values.
_ALLOWED_SCALER_SCOPE = "train"


def _read_json(path: Path) -> Any:
    """Read a JSON document, raising a clear error when it is missing."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Required run artifact not found: {path}")
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_run(run_dir: str | Path) -> tuple[Any, FeatureScaler]:
    """Load the saved model and scaler of one run.

    Parameters
    ----------
    run_dir:
        Directory such as ``results/cnn_lstm_m5_s0`` containing
        ``weights.keras``, ``scaler.json`` and ``run_info.json``.

    Returns
    -------
    tuple
        ``(model, scaler)`` where ``model`` is the Keras model restored from
        the best-validation checkpoint and ``scaler`` is the stored
        :class:`~src.data.scaling.FeatureScaler`.

    Raises
    ------
    ValueError
        If ``run_info.json`` records a scaler scope other than ``train``.
    RuntimeError
        If Keras cannot load the checkpoint; the message names the versions
        recorded in ``run_info.json`` (risk R9).
    """
    run_dir = Path(run_dir)
    run_info = _read_json(run_dir / "run_info.json")

    scope = run_info.get("scaler_scope")
    if scope is not None and scope != _ALLOWED_SCALER_SCOPE:
        raise ValueError(
            f"Run {run_dir} was produced with scaler_scope={scope!r}; "
            f"only {_ALLOWED_SCALER_SCOPE!r} (train-only) scalers are accepted "
            "for inference because 'all' uses test-period values"
        )

    scaler = FeatureScaler.from_dict(_read_json(run_dir / "scaler.json"))

    weights_path = run_dir / "weights.keras"
    if not weights_path.is_file():
        raise FileNotFoundError(
            f"Saved weights not found: {weights_path} (the file is gitignored; "
            "regenerate the run with src.run_experiment)"
        )

    import keras
    import tensorflow as tf

    try:
        model = tf.keras.models.load_model(weights_path)
    except Exception as exc:  # pragma: no cover - depends on the local install
        raise RuntimeError(
            f"Could not load {weights_path}. The run recorded tensorflow "
            f"{run_info.get('tensorflow')!r} and python "
            f"{run_info.get('python')!r}; the installed versions are "
            f"tensorflow {tf.__version__!r} and keras {keras.__version__!r}. "
            "See requirements.txt for the pinned environment."
        ) from exc

    return model, scaler


def load_test_windows(
    csv_path: str | Path,
    m: int,
    cfg: Config | None = None,
    scaler_scope: str = _ALLOWED_SCALER_SCOPE,
) -> dict[str, Any]:
    """Rebuild the chronological test windows for one raw CSV.

    The windows, split and target are identical to the experiment runner's
    (via :func:`src.run_experiment._build_clean_windows`), but nothing is
    scaled or evaluated here. The scaler scope is validated only: test windows
    do not depend on it, and inference never refits a scaler.

    Returns
    -------
    dict
        ``x``: test windows ``(N_test, m, F)`` on the raw feature scale;
        ``y_true``: actual next-day closes, price scale; ``dates``: the date of
        each predicted day, i.e. ``clean_df.Date[idx + 1]`` (the repo's window
        ``dates`` are the feature-row date ``t`` and the target is
        ``Price[t + 1]``); ``idx``: the target row index of each window;
        ``price``: the cleaned close series; ``clean_df``: the cleaned frame.
    """
    if scaler_scope != _ALLOWED_SCALER_SCOPE:
        raise ValueError(
            f"scaler_scope must be {_ALLOWED_SCALER_SCOPE!r}; got "
            f"{scaler_scope!r}. 'all' uses test-period values for scaling and "
            "must not be used for inference"
        )
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError(f"m must be a positive integer; got {m!r}")

    cfg = default_config() if cfg is None else cfg
    clean_df, split, _features, _target = _build_clean_windows(
        Path(csv_path), cfg, int(m)
    )
    test = split["test"]
    idx = np.asarray(test["idx"], dtype=np.intp)

    # The target of window row t is Price[t + 1]; report the predicted day.
    dates = pd.DatetimeIndex(clean_df["Date"].iloc[idx + 1])

    return {
        "x": np.asarray(test["Xw"]),
        "y_true": np.asarray(test["yw"], dtype=np.float64),
        "dates": dates,
        "idx": idx,
        "price": clean_df["Price"].to_numpy(dtype=np.float64),
        "clean_df": clean_df,
    }


def predict_price(
    model: Any, scaler: FeatureScaler, x_windows: np.ndarray
) -> np.ndarray:
    """Predict next-day closes on the price scale.

    The windows are transformed with the stored scaler (never refitted), the
    model predicts scaled targets and :meth:`FeatureScaler.inverse_target` maps
    them back to price units with the training target min/max.

    Returns
    -------
    numpy.ndarray
        One price-scale prediction per input window, shape ``(N,)``.
    """
    x = np.asarray(x_windows, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(
            f"x_windows must be 3-D (N, m, F); got shape {x.shape}"
        )
    if x.shape[0] == 0:
        raise ValueError("x_windows has zero samples")

    scaled_x = scaler.transform(x)
    raw = model.predict(scaled_x, verbose=0)
    scaled_predictions = np.asarray(raw, dtype=np.float64).reshape(-1)
    if scaled_predictions.size != x.shape[0]:
        raise ValueError(
            "model returned "
            f"{scaled_predictions.size} predictions for {x.shape[0]} windows"
        )
    return scaler.inverse_target(scaled_predictions)
