"""Offline tests for WP-C inference helpers and the plotting CLI.

No network access and no writes into ``results/``: every artifact is synthetic
and lives under ``tmp_path``. The real-weights checks are skipped when the
gitignored checkpoint is absent.
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from src.config import default_config
from src.inference import load_run, load_test_windows, predict_price
from src.run_experiment import _build_clean_windows

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "plot_test_predictions.py"
REAL_RUN = REPO_ROOT / "results" / "cnn_lstm_m5_s0"
REAL_CSV = REPO_ROOT / "data" / "raw" / "EGX_30_Historical_Data.csv"
PNG_MAGIC = b"\x89PNG"

#: A synthetic scaler independent of the synthetic CSV; only its round trip and
#: the inverse mapping of model outputs are exercised.
SCALER_DICT = {
    "feature_min": [1.0, 2.0, 0.5, 1.25, 0.0, -5.0],
    "feature_max": [10.0, 11.0, 9.5, 10.25, 100.0, 5.0],
    "target_min": 100.0,
    "target_max": 200.0,
    "feature_range": [0.0, 1.0],
}


def _load_script_module():
    """Load ``scripts/plot_test_predictions.py`` without requiring a package."""
    spec = importlib.util.spec_from_file_location("plot_test_predictions", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot_script = _load_script_module()


def _write_run(run_dir: Path, scope: str = "train") -> Path:
    """Write a minimal synthetic run directory (weights not required)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scaler.json").write_text(json.dumps(SCALER_DICT), encoding="utf-8")
    (run_dir / "run_info.json").write_text(
        json.dumps(
            {
                "model": "cnn_lstm",
                "m": 5,
                "seed": 0,
                "stage": "test",
                "scaler_scope": scope,
                "tensorflow": "test",
                "python": "test",
            }
        ),
        encoding="utf-8",
    )
    return run_dir


@pytest.fixture
def synthetic_run(make_csv, tmp_path):
    """Build a tiny saved CNN-LSTM run and its raw CSV under ``tmp_path``."""
    pytest.importorskip("tensorflow")
    from src.models.cnn_lstm import build_cnn_lstm

    cfg = default_config()
    csv_path = make_csv(tmp_path / "synthetic.csv")
    run_dir = _write_run(tmp_path / "results" / "cnn_lstm_m5_s0")
    model = build_cnn_lstm(5, len(cfg.features), cfg)
    model.save(run_dir / "weights.keras")
    return {"csv": csv_path, "run_dir": run_dir, "cfg": cfg}


def test_load_run_and_predict_price_round_trip(synthetic_run):
    model, scaler = load_run(synthetic_run["run_dir"])
    windows = load_test_windows(synthetic_run["csv"], 5)
    predictions = predict_price(model, scaler, windows["x"])

    assert predictions.shape == windows["y_true"].shape
    assert np.all(np.isfinite(predictions))
    # ReLU output plus the stored target bounds keeps predictions in range.
    assert predictions.min() >= SCALER_DICT["target_min"] - 1e-9
    assert predictions.max() <= SCALER_DICT["target_max"] + 1e-9

    # predict_price is exactly the stored scaler inverting the model output.
    scaled = np.asarray(model.predict(scaler.transform(windows["x"]), verbose=0))
    np.testing.assert_allclose(
        predictions, scaler.inverse_target(scaled.reshape(-1))
    )

    # The stored scaler round-trips price values.
    y = windows["y_true"][:5]
    np.testing.assert_allclose(scaler.inverse_target(scaler.transform_target(y)), y)


def test_load_run_refuses_non_train_scope(tmp_path):
    run_dir = _write_run(tmp_path / "all_scope", scope="all")

    with pytest.raises(ValueError, match="scaler_scope"):
        load_run(run_dir)


def test_load_run_reports_missing_weights(tmp_path):
    run_dir = _write_run(tmp_path / "no_weights")

    with pytest.raises(FileNotFoundError, match="weights"):
        load_run(run_dir)


def test_load_test_windows_refuses_all_scope(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")

    with pytest.raises(ValueError, match="scaler_scope"):
        load_test_windows(csv_path, 5, scaler_scope="all")


def test_load_test_windows_date_alignment(make_csv, tmp_path):
    cfg = default_config()
    csv_path = make_csv(tmp_path / "synthetic.csv")
    clean_df, split, _features, _target = _build_clean_windows(csv_path, cfg, 5)
    windows = load_test_windows(csv_path, 5, cfg)

    test_idx = np.asarray(split["test"]["idx"], dtype=np.intp)
    expected_dates = clean_df["Date"].iloc[test_idx + 1]
    np.testing.assert_array_equal(windows["dates"], expected_dates)
    np.testing.assert_allclose(
        windows["y_true"], clean_df["Price"].iloc[test_idx + 1].to_numpy()
    )

    # The first plotted date is the day after the first test window's last row.
    assert windows["dates"][0] == clean_df["Date"].iloc[test_idx[0] + 1]
    assert windows["dates"][0] != clean_df["Date"].iloc[test_idx[0]]


def test_plot_run_writes_only_png_in_output_dir(synthetic_run, tmp_path):
    windows = load_test_windows(synthetic_run["csv"], 5)
    out_dir = tmp_path / "figures"

    path, predictions = plot_script.plot_run(
        synthetic_run["run_dir"],
        windows,
        out_dir / "pred.png",
        "synthetic",
    )

    assert path == out_dir / "pred.png"
    assert predictions.shape == windows["y_true"].shape
    assert path.read_bytes().startswith(PNG_MAGIC)
    assert [item.name for item in out_dir.iterdir()] == ["pred.png"]
    assert not list(out_dir.rglob("*.json"))


def test_cli_refuses_output_outside_figures(tmp_path):
    results_dir = tmp_path / "results"
    outside = tmp_path / "elsewhere"

    code = plot_script.main(
        [
            "--results-dir",
            str(results_dir),
            "--out-dir",
            str(outside),
            "--seeds",
            "0",
        ]
    )

    assert code == 2
    assert not outside.exists()


def test_cli_writes_only_under_figures(synthetic_run):
    results_dir = synthetic_run["run_dir"].parent
    figures = results_dir / "figures"

    code = plot_script.main(
        [
            "--csv",
            str(synthetic_run["csv"]),
            "--results-dir",
            str(results_dir),
            "--seeds",
            "0",
        ]
    )

    assert code == 0
    assert [item.name for item in figures.iterdir()] == [
        "egx_cnn_lstm_m5_s0_actual_vs_pred.png"
    ]
    assert figures.joinpath(
        "egx_cnn_lstm_m5_s0_actual_vs_pred.png"
    ).read_bytes().startswith(PNG_MAGIC)
    assert not list(figures.rglob("*.json"))


@pytest.mark.skipif(
    not (REAL_RUN / "weights.keras").is_file(),
    reason="results/cnn_lstm_m5_s0/weights.keras is gitignored and absent",
)
def test_real_weights_produce_price_scale_test_predictions():
    model, scaler = load_run(REAL_RUN)
    windows = load_test_windows(REAL_CSV, 5)
    predictions = predict_price(model, scaler, windows["x"])

    assert predictions.shape == windows["y_true"].shape
    assert np.all(np.isfinite(predictions))


@pytest.mark.skipif(
    not (REAL_RUN / "weights.keras").is_file()
    or not (REAL_RUN / "test_final.json").is_file(),
    reason="real saved weights or test_final.json absent",
)
def test_real_weights_reproduce_reported_test_rmse():
    model, scaler = load_run(REAL_RUN)
    windows = load_test_windows(REAL_CSV, 5)
    predictions = predict_price(model, scaler, windows["x"])

    with (REAL_RUN / "test_final.json").open(encoding="utf-8") as handle:
        expected = float(json.load(handle)["metrics"]["price"]["RMSE"])
    recomputed = float(
        np.sqrt(np.mean(np.square(np.asarray(windows["y_true"]) - predictions)))
    )

    # Internal assertion only: no metric is printed or saved (risk R1).
    assert recomputed == pytest.approx(expected, rel=1e-3)
