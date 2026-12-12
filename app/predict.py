"""Pure helpers behind the Gradio demo (WP-E).

Nothing in this module imports Gradio: the UI lives in :mod:`app.demo` and the
tests can exercise prediction and validation without a browser stack. The
functions only read saved run artifacts (``weights.keras``, ``scaler.json``,
``run_info.json``) and the raw CSV. They never train, never fit a scaler, never
write a file and make no external network call.

The model takes ``m`` consecutive rows of Open, High, Low, Medium, Vol. and
Change %. ``Medium`` is derived as ``(High + Low) / 2`` and is never typed by
the user. ``Close`` is optional and is used only for the plot and for the
persistence value, except for ``delta``-target runs where the latest close is
required to reconstruct the price (``Price[t] + delta_hat``).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

# Non-interactive backend: the demo renders a Figure, it never opens a window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.config import default_config  # noqa: E402
from src.data.loading import clean, load_raw  # noqa: E402
from src.data.scaling import FeatureScaler  # noqa: E402
from src.inference import load_run  # noqa: E402

__all__ = [
    "DEFAULT_FEATURES",
    "PredictionResult",
    "ValidWindow",
    "WindowSample",
    "build_forecast_figure",
    "fill_window",
    "list_runs",
    "predict_next_close",
    "suggest_end_date",
    "validate_window",
]

DEFAULT_FEATURES: tuple[str, ...] = tuple(default_config().features)
MEDIUM = "Medium"
OPTIONAL_CLOSE = "Close"
#: The demo asks for these columns; Close is optional for level-target runs.
INPUT_COLUMNS: tuple[str, ...] = ("Open", "High", "Low", "Vol.", "Change %", OPTIONAL_CLOSE)


@dataclass(frozen=True)
class ValidWindow:
    """A cleaned, numeric input window ready for the model."""

    features: np.ndarray
    frame: pd.DataFrame
    feature_names: tuple[str, ...]
    close: float | None


@dataclass(frozen=True)
class PredictionResult:
    """One next-close prediction and the context the demo needs to show it."""

    prediction: float
    persistence: float | None
    target_mode: str
    out_of_range: bool
    warnings: tuple[str, ...]
    run_dir: str
    window_size: int


@dataclass(frozen=True)
class WindowSample:
    """Five consecutive rows taken from the dataset for the editable table."""

    window: pd.DataFrame
    dates: tuple[str, ...]
    next_date: str | None
    actual_next_close: float | None


def _to_float(value: Any) -> float:
    """Parse a table cell, accepting thousands commas and a trailing percent."""
    if value is None:
        return float("nan")
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = str(value).strip()
    if not text:
        return float("nan")
    text = text.replace(",", "").removesuffix("%").strip()
    try:
        return float(text)
    except ValueError as exc:
        raise ValueError(f"Not a number: {value!r}") from exc


def _read_json(path: Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def _run_features(run_dir: Path) -> tuple[str, ...]:
    """Feature order recorded in ``run_info.json``, else the default order."""
    info_path = Path(run_dir) / "run_info.json"
    if not info_path.is_file():
        return DEFAULT_FEATURES
    config = _read_json(info_path).get("config") or {}
    features = config.get("features")
    if isinstance(features, (list, tuple)) and len(features) > 0:
        return tuple(str(name) for name in features)
    return DEFAULT_FEATURES


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy whose column names are stripped strings."""
    frame = df.copy()
    frame.columns = [str(name).strip() for name in frame.columns]
    return frame


def validate_window(
    df: pd.DataFrame,
    m: int = 5,
    features: Sequence[str] = DEFAULT_FEATURES,
) -> ValidWindow:
    """Validate an editable 5x6 table and build the model input matrix.

    Parameters
    ----------
    df:
        Table with columns Open, High, Low, Vol., Change % and optionally Close.
        Medium is not required and is always derived as ``(High + Low) / 2``.
    m:
        Required number of rows (the selected run's look-back window).
    features:
        Feature order recorded for the run.

    Returns
    -------
    ValidWindow
        ``features`` has shape ``(m, len(features))`` in run order, ``frame``
        holds the parsed numeric table (with Medium) and ``close`` is the last
        row's close when the optional column was supplied.

    Raises
    ------
    ValueError
        For a non-DataFrame input, the wrong row count, missing columns,
        non-numeric or NaN required cells, or a negative volume.
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError("The window must be a pandas DataFrame (a 5x6 table)")
    if not isinstance(m, (int, np.integer)) or int(m) < 1:
        raise ValueError(f"m must be a positive integer; got {m!r}")
    m = int(m)

    frame = _normalise_columns(df)
    if len(frame) != m:
        raise ValueError(
            f"The window must have exactly {m} rows (one per look-back day); "
            f"got {len(frame)}"
        )

    features = tuple(str(name) for name in features)
    required = [name for name in features if name != MEDIUM]
    missing = [name for name in required if name not in frame.columns]
    if missing:
        raise ValueError(
            "Missing required column(s): " + ", ".join(missing)
        )

    parsed: dict[str, np.ndarray] = {}
    for name in required:
        values = np.array([_to_float(value) for value in frame[name]], dtype=np.float64)
        if np.isnan(values).any():
            row = int(np.flatnonzero(np.isnan(values))[0])
            raise ValueError(f"Column {name!r} has a missing/NaN value in row {row + 1}")
        if not np.isfinite(values).all():
            raise ValueError(f"Column {name!r} must contain finite numbers")
        parsed[name] = values

    if (parsed["Vol."] < 0.0).any():
        row = int(np.flatnonzero(parsed["Vol."] < 0.0)[0])
        raise ValueError(f"Vol. must be non-negative (row {row + 1})")

    # Medium is always derived, even if a stale value was supplied in the table.
    parsed[MEDIUM] = (parsed["High"] + parsed["Low"]) / 2.0

    matrix = np.column_stack([parsed[name] for name in features]).astype(
        np.float64, copy=False
    )

    close: float | None = None
    if OPTIONAL_CLOSE in frame.columns:
        closes = np.array(
            [_to_float(value) for value in frame[OPTIONAL_CLOSE]], dtype=np.float64
        )
        if not np.isnan(closes).all():
            if np.isnan(closes).any():
                raise ValueError(
                    "Close is optional, but if supplied every row needs a value"
                )
            if not np.isfinite(closes).all():
                raise ValueError("Close must contain finite numbers")
            close = float(closes[-1])

    numeric = pd.DataFrame(
        {name: parsed[name] for name in required if name != OPTIONAL_CLOSE}
    )
    numeric[MEDIUM] = parsed[MEDIUM]
    numeric = numeric.loc[
        :, [name for name in features if name in numeric.columns]
    ]
    if close is not None or OPTIONAL_CLOSE in frame.columns:
        numeric[OPTIONAL_CLOSE] = (
            np.array(
                [_to_float(value) for value in frame[OPTIONAL_CLOSE]],
                dtype=np.float64,
            )
            if OPTIONAL_CLOSE in frame.columns
            else np.full(m, np.nan)
        )
    return ValidWindow(
        features=matrix,
        frame=numeric,
        feature_names=features,
        close=close,
    )


def _range_warnings(
    scaler: FeatureScaler, values: np.ndarray, names: Sequence[str]
) -> tuple[str, ...]:
    """List the inputs that fall outside the training min/max in scaler.json."""
    stored = scaler.to_dict()
    lows = np.asarray(stored["feature_min"], dtype=np.float64)
    highs = np.asarray(stored["feature_max"], dtype=np.float64)
    if lows.size != values.shape[1]:
        return (
            "The stored scaler has "
            f"{lows.size} features but the window has {values.shape[1]}",
        )

    messages: list[str] = []
    for column, name in enumerate(names):
        column_values = values[:, column]
        above = column_values > highs[column] + 1e-12
        below = column_values < lows[column] - 1e-12
        if above.any():
            worst = float(column_values[above].max())
            messages.append(
                f"{name} value {worst:g} is above the training maximum "
                f"{highs[column]:g}"
            )
        if below.any():
            worst = float(column_values[below].min())
            messages.append(
                f"{name} value {worst:g} is below the training minimum "
                f"{lows[column]:g}"
            )
    if not messages:
        return ()
    return (
        "Input outside the training range stored in scaler.json "
        "(extrapolation; this is the documented failure mode): "
        + "; ".join(messages),
    )


def predict_next_close(
    run_dir: str | Path,
    window: pd.DataFrame,
    last_close: float | None = None,
) -> PredictionResult:
    """Predict the next EGX 30 close in price units from one input window.

    The saved model and the **stored** scaler are loaded with
    :func:`src.inference.load_run`; nothing is refitted and no file is written.
    For ``level`` targets the model output is mapped back with the training
    price min/max. For ``delta`` targets the predicted change is added to the
    latest close (``last_close`` or the last Close cell).

    Raises
    ------
    ValueError
        For an invalid window, a delta run without a latest close, a scaler
        mismatch, or a non-finite prediction.
    FileNotFoundError
        When the selected run has no ``weights.keras`` (the file is gitignored).
    """
    run_dir = Path(run_dir)
    run_info_path = run_dir / "run_info.json"
    m = None
    if run_info_path.is_file():
        m = _read_json(run_info_path).get("m")
    features = _run_features(run_dir)

    model, scaler = load_run(run_dir)
    if m is None:
        input_shape = getattr(model, "input_shape", None)
        if isinstance(input_shape, tuple) and len(input_shape) >= 3:
            m = int(input_shape[1])
        else:  # pragma: no cover - every saved model has a 3-D input
            m = len(window) if isinstance(window, pd.DataFrame) else 5
        m = int(m)

    valid = validate_window(window, m=int(m), features=features)

    scaled = scaler.transform(valid.features[np.newaxis, :, :])
    raw = np.asarray(model.predict(scaled, verbose=0), dtype=np.float64).reshape(-1)
    if raw.size != 1:
        raise ValueError(
            f"Model returned {raw.size} predictions for one window "
            f"(run {run_dir})"
        )

    close = last_close if last_close is not None else valid.close
    if close is not None:
        close = float(close)
        if not np.isfinite(close):
            raise ValueError("last_close must be a finite number")

    if scaler.target_mode == "delta":
        if close is None:
            raise ValueError(
                "This run predicts a next-day change (delta target), so the "
                "latest close is required to reconstruct the price. Fill the "
                "Close column (or pass last_close)."
            )
        price = float(scaler.reconstruct_price(raw, np.array([close]))[0])
    else:
        price = float(scaler.inverse_target(raw)[0])

    if not np.isfinite(price):
        raise ValueError(
            f"The model produced a non-finite prediction for {run_dir}"
        )

    warnings = _range_warnings(scaler, valid.features, valid.feature_names)
    return PredictionResult(
        prediction=price,
        persistence=close,
        target_mode=scaler.target_mode,
        out_of_range=bool(warnings),
        warnings=warnings,
        run_dir=str(run_dir),
        window_size=int(m),
    )


def list_runs(results_dir: str | Path) -> list[str]:
    """Return saved runs under ``results_dir`` as labels relative to its parent.

    Only directories that contain ``weights.keras`` are listed. The labels look
    like ``results/cnn_lstm_m5_s0`` or ``results/bonus/cnn_lstm_delta_m5_s0``
    and can be resolved from the repository root.
    """
    root = Path(results_dir)
    if not root.is_absolute():
        root = Path(__file__).resolve().parents[1] / root
    if not root.is_dir():
        return []
    return sorted(
        f"{root.name}/{path.parent.relative_to(root).as_posix()}"
        for path in root.rglob("weights.keras")
    )


def _parse_date(value: str | None) -> pd.Timestamp | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        return pd.Timestamp(pd.to_datetime(str(value).strip(), errors="raise"))
    except (ValueError, TypeError) as exc:
        raise ValueError(
            f"Could not parse the end date {value!r}; use YYYY-MM-DD"
        ) from exc


def fill_window(
    csv_path: str | Path,
    end_date: str | None = None,
    m: int = 5,
) -> WindowSample:
    """Take the ``m`` dataset rows ending on or before ``end_date``.

    ``Prices`` is exposed as the optional ``Close`` column and the actual next
    close (the row after the window) is returned when the dataset has it. No
    scaling, prediction or file write happens here.
    """
    if not isinstance(m, (int, np.integer)) or int(m) < 1:
        raise ValueError(f"m must be a positive integer; got {m!r}")
    m = int(m)

    frame = clean(load_raw(Path(csv_path)))
    if len(frame) < m:
        raise ValueError(f"The dataset has {len(frame)} rows; need at least {m}")

    stop = _parse_date(end_date)
    if stop is None:
        last_index = len(frame) - 1
    else:
        eligible = np.flatnonzero(frame["Date"] <= stop)
        if eligible.size == 0:
            raise ValueError(
                f"No dataset rows on or before {stop.date().isoformat()}"
            )
        last_index = int(eligible[-1])

    start_index = last_index - m + 1
    if start_index < 0:
        raise ValueError(
            f"Not enough rows on or before {frame['Date'].iloc[last_index].date()}"
            f" to build a {m}-day window"
        )

    rows = frame.iloc[start_index : last_index + 1]
    window = pd.DataFrame(
        {
            "Open": rows["Open"].to_numpy(),
            "High": rows["High"].to_numpy(),
            "Low": rows["Low"].to_numpy(),
            "Vol.": rows["Vol."].to_numpy(),
            "Change %": rows["Change %"].to_numpy(),
            OPTIONAL_CLOSE: rows["Price"].to_numpy(),
        }
    )

    has_next = last_index + 1 < len(frame)
    next_row = frame.iloc[last_index + 1] if has_next else None
    return WindowSample(
        window=window.reset_index(drop=True),
        dates=tuple(
            date.date().isoformat() for date in pd.DatetimeIndex(rows["Date"])
        ),
        next_date=next_row["Date"].date().isoformat() if has_next else None,
        actual_next_close=float(next_row["Price"]) if has_next else None,
    )


def suggest_end_date(csv_path: str | Path) -> str:
    """Return the second-to-last dataset date, a test-period day with a known next close."""
    frame = clean(load_raw(Path(csv_path)))
    if len(frame) < 2:
        raise ValueError("The dataset needs at least two rows")
    return frame["Date"].iloc[-2].date().isoformat()


def build_forecast_figure(
    dates: Sequence[str],
    closes: Sequence[float],
    next_date: str | None,
    prediction: float,
    actual: float | None = None,
):
    """Return a matplotlib Figure of the input closes and the forecast.

    The figure is returned, never saved, so the demo writes no files. ``actual``
    is shown when the window came from the dataset and the next close is known.
    """
    date_labels = [str(value) for value in dates]
    close_values = np.asarray(list(closes), dtype=np.float64).reshape(-1)
    if len(date_labels) != close_values.size:
        raise ValueError(
            f"Need one date per close; got {len(date_labels)} dates and "
            f"{close_values.size} closes"
        )
    if close_values.size == 0:
        raise ValueError("Need at least one input close to plot")
    if not np.isfinite(close_values).all():
        raise ValueError("All input closes must be finite to plot the window")

    future_label = str(next_date) if next_date else "next day"

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(
        date_labels,
        close_values,
        color="black",
        marker="o",
        label="Input closes",
    )
    ax.plot(
        [future_label],
        [float(prediction)],
        color="red",
        marker="o",
        linestyle="none",
        markersize=9,
        label="Prediction",
    )
    if actual is not None and np.isfinite(actual):
        ax.plot(
            [future_label],
            [float(actual)],
            color="green",
            marker="x",
            linestyle="none",
            markersize=10,
            label="Actual next close",
        )
    ax.set_title("Next-close forecast")
    ax.set_xlabel("Date")
    ax.set_ylabel("EGX 30 close (price units)")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig
