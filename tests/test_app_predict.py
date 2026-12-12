"""Offline tests for the WP-E demo helpers and UI shell.

No network access and no writes into ``results/``: models are tiny synthetic
Keras checkpoints under ``tmp_path`` and the real-weights test is skipped when
the gitignored checkpoint is absent. Importing :mod:`app.predict` must not pull
in Gradio, which is checked in a fresh subprocess.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.predict import (
    DEFAULT_FEATURES,
    fill_window,
    list_runs,
    predict_next_close,
    suggest_end_date,
    validate_window,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REAL_RUN = REPO_ROOT / "results" / "cnn_lstm_m5_s0"
REAL_CSV = REPO_ROOT / "data" / "raw" / "EGX_30_Historical_Data.csv"

SCALER_DICT = {
    "feature_min": [0.0, 0.0, 0.0, -10.0, 0.0, -100.0],
    "feature_max": [1_000_000.0, 1_000_000.0, 1_000_000.0, 1_000_000.0, 1_000_000.0, 100.0],
    "target_min": 1_000.0,
    "target_max": 60_000.0,
    "feature_range": [0.0, 1.0],
}


def _window(rows: int = 5) -> pd.DataFrame:
    """Return a valid numeric window; Medium is deliberately wrong and ignored."""
    return pd.DataFrame(
        {
            "Open": [10_000.0 + i for i in range(rows)],
            "High": [10_100.0 + i for i in range(rows)],
            "Low": [9_900.0 + i for i in range(rows)],
            "Medium": [0.0] * rows,
            "Vol.": [100.0 + i for i in range(rows)],
            "Change %": [0.5] * rows,
            "Close": [10_050.0 + i for i in range(rows)],
        }
    )


def _write_run(
    run_dir: Path,
    scaler_dict: dict | None = None,
    model=None,
    m: int = 5,
) -> Path:
    """Write a run directory with the metadata, scaler and optional weights."""
    run_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(SCALER_DICT if scaler_dict is None else scaler_dict)
    (run_dir / "scaler.json").write_text(json.dumps(payload), encoding="utf-8")
    (run_dir / "run_info.json").write_text(
        json.dumps(
            {
                "model": "cnn_lstm",
                "m": m,
                "seed": 0,
                "stage": "test",
                "scaler_scope": "train",
                "config": {"features": list(DEFAULT_FEATURES)},
            }
        ),
        encoding="utf-8",
    )
    if model is not None:
        model.save(run_dir / "weights.keras")
    return run_dir


@pytest.fixture
def tiny_model():
    """Build and return a deterministic tiny Keras model (no training)."""
    pytest.importorskip("tensorflow")
    import keras

    inputs = keras.Input(shape=(5, len(DEFAULT_FEATURES)))
    flat = keras.layers.Flatten()(inputs)
    outputs = keras.layers.Dense(1, activation="linear")(flat)
    return keras.Model(inputs, outputs)


@pytest.fixture
def synthetic_run(tmp_path, tiny_model):
    return _write_run(tmp_path / "results" / "cnn_lstm_m5_s0", model=tiny_model)


def test_validate_window_derives_medium():
    window = _window()
    valid = validate_window(window)

    assert valid.feature_names == DEFAULT_FEATURES
    assert valid.features.shape == (5, 6)
    # The supplied Medium column is ignored; the derived value is (High+Low)/2.
    np.testing.assert_allclose(
        valid.features[:, DEFAULT_FEATURES.index("Medium")],
        (window["High"].to_numpy() + window["Low"].to_numpy()) / 2.0,
    )
    assert valid.close == pytest.approx(10_054.0)


@pytest.mark.parametrize("rows", [4, 6])
def test_validate_window_rejects_wrong_row_count(rows):
    with pytest.raises(ValueError, match="exactly 5 rows"):
        validate_window(_window(rows))


def test_validate_window_rejects_nan():
    window = _window()
    window.loc[2, "Vol."] = np.nan

    with pytest.raises(ValueError, match="Vol."):
        validate_window(window)


def test_validate_window_rejects_negative_volume():
    window = _window()
    window.loc[1, "Vol."] = -5.0

    with pytest.raises(ValueError, match="non-negative"):
        validate_window(window)


def test_validate_window_parses_commas_and_percent():
    window = _window().astype(object)
    window["Open"] = ["10,000.00"] * 5
    window["Change %"] = ["0.50%"] * 5

    valid = validate_window(window)

    np.testing.assert_allclose(valid.features[:, 0], 10_000.0)
    np.testing.assert_allclose(valid.features[:, -1], 0.5)


def test_predict_next_close_level_uses_stored_scaler(synthetic_run):
    window = _window()
    valid = validate_window(window)
    result = predict_next_close(synthetic_run, window)

    model = __import__("keras").models.load_model(
        synthetic_run / "weights.keras"
    )
    from src.data.scaling import FeatureScaler

    scaler = FeatureScaler.from_dict(SCALER_DICT)
    raw = model.predict(scaler.transform(valid.features[np.newaxis]), verbose=0)
    expected = scaler.inverse_target(np.asarray(raw).reshape(-1))[0]

    assert result.prediction == pytest.approx(expected)
    assert result.persistence == pytest.approx(10_054.0)
    assert result.target_mode == "level"
    assert result.window_size == 5
    assert not result.out_of_range


def test_predict_next_close_warns_outside_training_range(synthetic_run):
    window = _window()
    window["High"] = 2_000_000.0

    result = predict_next_close(synthetic_run, window)

    assert result.out_of_range
    assert len(result.warnings) == 1
    assert "training" in result.warnings[0].lower()
    assert "High" in result.warnings[0]


def test_predict_next_close_delta_requires_and_uses_last_close(tmp_path, tiny_model):
    delta_scaler = dict(SCALER_DICT)
    delta_scaler["target_mode"] = "delta"
    delta_scaler["delta_std"] = 100.0
    run_dir = _write_run(
        tmp_path / "results" / "cnn_lstm_delta_m5_s0",
        scaler_dict=delta_scaler,
        model=tiny_model,
    )

    with pytest.raises(ValueError, match="latest close"):
        predict_next_close(run_dir, _window().drop(columns=["Close"]))

    window = _window()
    result = predict_next_close(run_dir, window)

    model = __import__("keras").models.load_model(run_dir / "weights.keras")
    from src.data.scaling import FeatureScaler

    scaler = FeatureScaler.from_dict(delta_scaler)
    valid = validate_window(window)
    raw = model.predict(scaler.transform(valid.features[np.newaxis]), verbose=0)
    expected = 10_054.0 + 100.0 * float(np.asarray(raw).reshape(-1)[0])

    assert result.target_mode == "delta"
    assert result.prediction == pytest.approx(expected)


def test_predict_next_close_reports_missing_weights(tmp_path):
    run_dir = _write_run(tmp_path / "results" / "no_weights")

    with pytest.raises(FileNotFoundError, match="weights"):
        predict_next_close(run_dir, _window())


def test_importing_predict_does_not_import_gradio():
    code = (
        "import sys; import app.predict; "
        "assert 'gradio' not in sys.modules, 'app.predict imported gradio'"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr


def test_fill_window_from_dataset(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")
    end_date = suggest_end_date(csv_path)
    sample = fill_window(csv_path, end_date, m=5)

    assert sample.window.shape == (5, 6)
    assert list(sample.window.columns) == [
        "Open",
        "High",
        "Low",
        "Vol.",
        "Change %",
        "Close",
    ]
    assert len(sample.dates) == 5
    assert sample.dates == tuple(sorted(sample.dates))
    assert sample.next_date is not None
    assert sample.actual_next_close is not None
    assert sample.actual_next_close > 0
    # The sample feeds the same validation path as a typed table.
    assert validate_window(sample.window).features.shape == (5, 6)


def test_fill_window_rejects_unparseable_end_date(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")

    with pytest.raises(ValueError, match="end date"):
        fill_window(csv_path, "not-a-date")


def test_list_runs_scans_weights(tmp_path):
    results = tmp_path / "results"
    _write_run(results / "cnn_lstm_m5_s0")
    (results / "cnn_lstm_m5_s0" / "weights.keras").write_bytes(b"placeholder")
    (results / "bonus" / "cnn_lstm_delta_m5_s0").mkdir(parents=True)
    (results / "bonus" / "cnn_lstm_delta_m5_s0" / "weights.keras").write_bytes(
        b"placeholder"
    )

    assert list_runs(results) == [
        "results/bonus/cnn_lstm_delta_m5_s0",
        "results/cnn_lstm_m5_s0",
    ]


def test_demo_blocks_build_without_launching():
    pytest.importorskip("gradio")
    import app.demo

    demo = app.demo.build_demo()

    assert demo is not None
    assert app.demo.BANNER == (
        "Research demo, not trading advice; this model scores worse than "
        "persistence on the EGX test period"
    )


@pytest.mark.skipif(
    not (REAL_RUN / "weights.keras").is_file(),
    reason="results/cnn_lstm_m5_s0/weights.keras is gitignored and absent",
)
def test_real_weights_predict_from_a_dataset_window():
    sample = fill_window(REAL_CSV, suggest_end_date(REAL_CSV), m=5)

    result = predict_next_close(REAL_RUN, sample.window)

    assert np.isfinite(result.prediction)
    assert result.target_mode == "level"
    assert result.persistence == pytest.approx(
        sample.window["Close"].iloc[-1]
    )
