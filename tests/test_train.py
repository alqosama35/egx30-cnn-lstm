"""Tests for the WP08 training loop."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import json
from dataclasses import replace

import numpy as np
import pytest

from src.config import Config
from src.models.cnn_lstm import build_cnn_lstm
from src.training.train import save_history, set_seeds, train_model


def _tiny_config() -> Config:
    return replace(Config(), max_epochs=2, patience=1, batch_size=8)


def _data(seed: int = 0):
    rng = np.random.default_rng(seed)
    X = rng.random((40, 5, 6), dtype=np.float32)
    y = rng.random((40,), dtype=np.float32)
    return X, y


def _train_once(seed: int = 0):
    """Build a fresh model with ``seed`` applied and run the tiny smoke fit."""
    cfg = _tiny_config()
    X, y = _data(seed=0)
    set_seeds(seed)
    model = build_cnn_lstm(5, 6, cfg)
    return train_model(
        model,
        X[:32],
        y[:32],
        X[32:],
        y[32:],
        cfg,
        seed=seed,
    )


def test_set_seeds_is_reproducible():
    set_seeds(0)
    first = np.random.rand()

    set_seeds(0)
    second = np.random.rand()

    assert first == second


def test_set_seeds_enables_op_determinism():
    set_seeds(1)

    import tensorflow as tf

    is_enabled = getattr(tf.config.experimental, "is_op_determinism_enabled", None)
    if is_enabled is None:
        pytest.skip("TensorFlow build has no op-determinism query API")

    assert is_enabled() is True


def test_smoke_run_history_keys_and_lengths(tmp_path):
    cfg = _tiny_config()
    X, y = _data(seed=1)
    model = build_cnn_lstm(5, 6, cfg)
    checkpoint = tmp_path / "checkpoints" / "weights.keras"

    _, history = train_model(
        model,
        X[:32],
        y[:32],
        X[32:],
        y[32:],
        cfg,
        seed=0,
        checkpoint_path=checkpoint,
    )

    for key in (
        "loss",
        "val_loss",
        "mae",
        "val_mae",
        "epochs_run",
        "best_epoch",
        "best_val_loss",
    ):
        assert key in history

    assert 1 <= history["epochs_run"] <= 2
    assert len(history["loss"]) == history["epochs_run"]
    assert len(history["val_loss"]) == history["epochs_run"]
    assert len(history["mae"]) == history["epochs_run"]
    assert len(history["val_mae"]) == history["epochs_run"]
    assert all(np.isfinite(history[key]).all() for key in ("loss", "val_loss", "mae", "val_mae"))
    assert 1 <= history["best_epoch"] <= history["epochs_run"]
    assert history["best_val_loss"] == pytest.approx(min(history["val_loss"]))
    assert checkpoint.exists()


def test_same_seed_gives_same_val_loss():
    _, first = _train_once(seed=0)
    _, second = _train_once(seed=0)

    assert first["epochs_run"] >= 1
    assert len(first["val_loss"]) == len(second["val_loss"])
    assert np.allclose(first["val_loss"], second["val_loss"], atol=1e-5, rtol=1e-5)


def test_zero_train_rows_raise():
    cfg = _tiny_config()
    X, y = _data()
    model = build_cnn_lstm(5, 6, cfg)

    with pytest.raises(ValueError):
        train_model(
            model,
            np.zeros((0, 5, 6), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            X[32:],
            y[32:],
            cfg,
            seed=0,
        )


def test_zero_val_rows_and_length_mismatch_raise():
    cfg = _tiny_config()
    X, y = _data()
    model = build_cnn_lstm(5, 6, cfg)

    with pytest.raises(ValueError):
        train_model(model, X[:32], y[:32], np.zeros((0, 5, 6), np.float32), y[32:], cfg, 0)

    with pytest.raises(ValueError):
        train_model(model, X[:32], y[:31], X[32:], y[32:], cfg, 0)


def test_save_history_writes_json_and_creates_parents(tmp_path):
    path = tmp_path / "missing" / "nested" / "history.json"
    history = {
        "loss": [1.0, np.float32(0.5)],
        "val_loss": [1.5, np.float32(0.75)],
        "mae": [0.9, 0.4],
        "val_mae": [1.1, 0.6],
        "epochs_run": np.int64(2),
        "best_epoch": 2,
        "best_val_loss": np.float32(0.75),
    }

    save_history(history, path)

    assert path.exists()
    with path.open(encoding="utf-8") as handle:
        loaded = json.load(handle)

    assert loaded == {
        "loss": [1.0, 0.5],
        "val_loss": [1.5, 0.75],
        "mae": [0.9, 0.4],
        "val_mae": [1.1, 0.6],
        "epochs_run": 2,
        "best_epoch": 2,
        "best_val_loss": 0.75,
    }
