"""Tests for the WP-D1 next-day-change variant (synthetic data only).

No test writes into ``results/`` and none needs the network: every run uses a
synthetic CSV under ``tmp_path`` (or a temporary working directory).
"""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, default_config
from src.data.features import build_features
from src.data.scaling import FeatureScaler
from src.data.windows import make_windows
from src.run_experiment import (
    _delta_targets,
    _fit_scaler,
    _metrics_from_predictions,
    main,
)

ORIGINAL_DEFAULTS = {
    "features": ("Open", "High", "Low", "Medium", "Vol.", "Change %"),
    "target": "Price",
    "window_candidates": (5, 21, 42),
    "train_frac": 0.8,
    "val_frac_of_train": 0.1,
    "batch_size": 32,
    "max_epochs": 50,
    "patience": 10,
    "learning_rate": 0.0005,
    "loss": "huber",
    "conv_filters": 32,
    "conv_kernel": 3,
    "lstm_units": 128,
    "dropout": 0.2,
    "seeds": (0, 1, 2),
    "raw_csv": Path("data/raw/EGX_30_Historical_Data.csv"),
    "results_dir": Path("results"),
}


def _run_args(model, stage, csv_path, *extra):
    return [
        "--model",
        model,
        "--m",
        "5",
        "--seed",
        "0",
        "--stage",
        stage,
        "--epochs",
        "2",
        "--csv",
        str(csv_path),
        *extra,
    ]


def _layers(model):
    import tensorflow as tf

    return [
        layer
        for layer in model.layers
        if not isinstance(layer, tf.keras.layers.InputLayer)
    ]


def test_original_config_fields_are_unchanged():
    cfg = default_config()

    for name, expected in ORIGINAL_DEFAULTS.items():
        assert getattr(cfg, name) == expected, name
    # The new fields default to the original behaviour and the bonus out-dir.
    assert cfg.variant == "level"
    assert cfg.bonus_results_dir == Path("results/bonus")


def test_level_output_is_relu_and_delta_output_is_linear():
    pytest.importorskip("tensorflow")
    from src.models.cnn_lstm import build_cnn_lstm

    cfg = Config()
    original = build_cnn_lstm(5, 6, cfg)
    explicit_relu = build_cnn_lstm(5, 6, cfg, output_activation="relu")
    delta = build_cnn_lstm(5, 6, cfg, output_activation="linear")

    assert _layers(original)[-1].get_config()["activation"] == "relu"
    assert _layers(explicit_relu)[-1].get_config()["activation"] == "relu"
    assert _layers(delta)[-1].get_config()["activation"] == "linear"

    # Only the output activation differs; every other layer config is identical.
    original_layers = _layers(original)
    delta_layers = _layers(delta)
    assert [type(layer) for layer in original_layers] == [
        type(layer) for layer in delta_layers
    ]
    for index, (left, right) in enumerate(zip(original_layers, delta_layers)):
        if index == len(original_layers) - 1:
            continue
        left_config = {k: v for k, v in left.get_config().items() if k != "name"}
        right_config = {k: v for k, v in right.get_config().items() if k != "name"}
        assert left_config == right_config

    with pytest.raises(ValueError, match="output_activation"):
        build_cnn_lstm(5, 6, cfg, output_activation="sigmoid")


def test_delta_target_is_next_day_price_change_on_handmade_series():
    price = np.array([100.0, 101.0, 99.0, 105.0, 105.0])
    # ``build_features`` convention: target[t] = Price[t + 1].
    target = price[1:]

    delta = _delta_targets(target, price)

    np.testing.assert_allclose(delta, [1.0, -2.0, 6.0, 0.0])

    frame = pd.DataFrame(
        {
            "Date": pd.bdate_range("2024-01-01", periods=len(price)),
            "Price": price,
            "Open": price,
            "High": price,
            "Low": price,
            "Vol.": np.full(len(price), 1.0),
            "Change %": np.zeros(len(price)),
        }
    )
    features, target, _dates = build_features(frame, default_config().features)
    _xw, yw, idx = make_windows(features, target, m=2)

    delta_all = _delta_targets(target, price)
    np.testing.assert_allclose(yw, price[idx + 1])
    np.testing.assert_allclose(delta_all[idx], price[idx + 1] - price[idx])


def test_delta_scaler_round_trip_and_price_reconstruction():
    x = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    price_train = np.array([100.0, 150.0, 200.0])
    delta_train = np.array([40.0, -10.0, 30.0])

    scaler = FeatureScaler().fit_delta(x, price_train, delta_train)

    assert scaler.target_mode == "delta"
    expected_std = float(np.std(delta_train))
    assert scaler.to_dict()["delta_std"] == pytest.approx(expected_std)

    scaled = scaler.transform_target(delta_train)
    np.testing.assert_allclose(scaled, delta_train / expected_std, atol=1e-12)
    np.testing.assert_allclose(scaler.inverse_target(scaled), delta_train, atol=1e-12)

    last_close = np.array([210.0, 180.0, 205.0])
    predicted_price = scaler.reconstruct_price(scaled, last_close)
    np.testing.assert_allclose(predicted_price, last_close + delta_train, atol=1e-12)


def test_delta_scaler_uses_only_training_deltas():
    price = 100.0 + np.cumsum(np.tile([1.0, -2.0, 3.0, -1.0], 5))
    target = price[1:]
    features = np.arange(19 * 2, dtype=np.float64).reshape(19, 2)
    xw = features[:, None, :]
    delta = _delta_targets(target, price)
    split = {
        "train": {
            "Xw": xw[:10],
            "yw": target[:10],
            "idx": np.arange(10, dtype=np.intp),
        }
    }

    scaler = _fit_scaler(
        split, features, target, "train", delta=delta, variant="delta"
    )

    # Changing only validation/test deltas cannot move the stored train scale.
    changed = delta.copy()
    changed[10:] += 10_000.0
    changed_scaler = _fit_scaler(
        split, features, target, "train", delta=changed, variant="delta"
    )

    expected_std = float(np.std(delta[:10]))
    assert scaler.to_dict()["delta_std"] == pytest.approx(expected_std)
    assert changed_scaler.to_dict()["delta_std"] == pytest.approx(expected_std)


def test_delta_scaled_metrics_use_the_original_train_price_scaler():
    x = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    price_train = np.array([100.0, 150.0, 200.0])
    delta_train = np.array([40.0, -10.0, 30.0])
    scaler = FeatureScaler().fit_delta(x, price_train, delta_train)

    y_price = np.array([205.0, 190.0, 215.0])
    last_close = np.array([200.0, 185.0, 210.0])
    predicted_scaled = np.array([0.5, -0.25, 0.1])

    metrics = _metrics_from_predictions(
        scaler, predicted_scaled, y_price, np.zeros_like(y_price), last_close
    )

    predicted_price = last_close + scaler.inverse_target(predicted_scaled)
    expected_price = {
        "MAE": float(np.mean(np.abs(y_price - predicted_price))),
        "MSE": float(np.mean((y_price - predicted_price) ** 2)),
        "RMSE": float(np.sqrt(np.mean((y_price - predicted_price) ** 2))),
    }
    scaled_true = scaler.transform_price(y_price)
    scaled_pred = scaler.transform_price(predicted_price)
    expected_scaled = {
        "MAE": float(np.mean(np.abs(scaled_true - scaled_pred))),
        "MSE": float(np.mean((scaled_true - scaled_pred) ** 2)),
        "RMSE": float(np.sqrt(np.mean((scaled_true - scaled_pred) ** 2))),
    }

    assert metrics["price"] == pytest.approx(expected_price)
    assert metrics["scaled"] == pytest.approx(expected_scaled)


def test_delta_scaler_dict_round_trip_and_old_scale_dict_is_unchanged():
    x = np.array([[0.0, 10.0], [5.0, 20.0], [10.0, 30.0]])
    price = np.array([100.0, 150.0, 200.0])
    delta = np.array([40.0, -10.0, 30.0])

    delta_scaler = FeatureScaler().fit_delta(x, price, delta)
    restored = FeatureScaler.from_dict(json.loads(json.dumps(delta_scaler.to_dict())))
    assert restored.target_mode == "delta"
    probe = np.array([0.25, -0.5, 1.5])
    np.testing.assert_allclose(
        restored.inverse_target(probe), delta_scaler.inverse_target(probe)
    )

    # The original level scaler keeps exactly its five old keys.
    level_scaler = FeatureScaler().fit(x, price)
    assert set(level_scaler.to_dict()) == {
        "feature_min",
        "feature_max",
        "target_min",
        "target_max",
        "feature_range",
    }
    assert FeatureScaler.from_dict(level_scaler.to_dict()).target_mode == "level"


def test_delta_val_stage_smoke_writes_price_metrics_and_bonus_run(
    make_csv, tmp_path, monkeypatch
):
    pytest.importorskip("tensorflow")
    csv_path = make_csv(tmp_path / "synthetic.csv")
    # Run from tmp_path with no --out-dir: the variant's default is results/bonus.
    monkeypatch.chdir(tmp_path)

    assert main(_run_args("cnn_lstm", "val", csv_path, "--variant", "delta")) == 0

    out_dir = tmp_path / "results" / "bonus"
    run_dir = out_dir / "cnn_lstm_delta_m5_s0"
    for name in (
        "history.json",
        "scaler.json",
        "loss.png",
        "run_info.json",
        "val_metrics.json",
    ):
        assert (run_dir / name).exists(), name

    with (run_dir / "val_metrics.json").open(encoding="utf-8") as handle:
        val_metrics = json.load(handle)
    assert val_metrics["model"] == "cnn_lstm_delta"
    assert set(val_metrics["metrics"]) == {"price", "scaled"}
    for scale in ("price", "scaled"):
        assert set(val_metrics["metrics"][scale]) == {"MAE", "MSE", "RMSE"}
        assert all(
            np.isfinite(value) and value >= 0.0
            for value in val_metrics["metrics"][scale].values()
        )

    with (run_dir / "scaler.json").open(encoding="utf-8") as handle:
        scaler = json.load(handle)
    assert scaler["target_mode"] == "delta"
    assert scaler["delta_std"] > 0.0

    with (out_dir / "summary_val.csv").open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert [row["model"] for row in rows] == ["cnn_lstm_delta"]

    assert not list(out_dir.rglob("test_final.json"))


def test_delta_test_stage_requires_confirm_and_is_single_use(make_csv, tmp_path):
    pytest.importorskip("tensorflow")
    csv_path = make_csv(tmp_path / "synthetic.csv")
    out_dir = tmp_path / "results"

    assert (
        main(
            _run_args(
                "cnn_lstm",
                "test",
                csv_path,
                "--variant",
                "delta",
                "--out-dir",
                str(out_dir),
            )
        )
        == 2
    )
    assert not out_dir.exists() or not list(out_dir.rglob("test_final.json"))

    args = _run_args(
        "cnn_lstm",
        "test",
        csv_path,
        "--variant",
        "delta",
        "--confirm-final",
        "--out-dir",
        str(out_dir),
    )
    assert main(args) == 0

    marker = out_dir / "cnn_lstm_delta_m5_s0" / "test_final.json"
    assert marker.exists()
    assert (out_dir / "persistence_test.json").exists()
    before = marker.read_bytes()

    assert main(args) == 3
    assert marker.read_bytes() == before


def test_delta_variant_rejects_the_baseline_model(tmp_path):
    # No data are loaded: the variant/model check happens before the pipeline.
    code = main(
        [
            "--model",
            "baseline",
            "--variant",
            "delta",
            "--m",
            "5",
            "--seed",
            "0",
            "--stage",
            "val",
        ]
    )

    assert code == 2
