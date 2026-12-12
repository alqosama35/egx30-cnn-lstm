"""Tests for the WP01 configuration module."""

from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from src.config import Config, default_config


def test_defaults_match_planned_values():
    cfg = Config()

    assert cfg.features == ("Open", "High", "Low", "Medium", "Vol.", "Change %")
    assert cfg.target == "Price"
    assert cfg.window_candidates == (5, 21, 42)
    assert cfg.train_frac == 0.8
    assert cfg.val_frac_of_train == 0.1
    assert cfg.batch_size == 32
    assert cfg.max_epochs == 50
    assert cfg.patience == 10
    assert cfg.learning_rate == 0.0005
    assert cfg.loss == "huber"
    assert cfg.conv_filters == 32
    assert cfg.conv_kernel == 3
    assert cfg.lstm_units == 128
    assert cfg.dropout == 0.2
    assert cfg.seeds == (0, 1, 2)
    assert cfg.raw_csv == Path("data/raw/EGX_30_Historical_Data.csv")
    assert cfg.results_dir == Path("results")


def test_config_is_frozen():
    cfg = Config()

    with pytest.raises(FrozenInstanceError):
        cfg.batch_size = 64

    with pytest.raises(FrozenInstanceError):
        cfg.features = ("Open",)


def test_features_has_six_entries_in_order():
    assert len(Config().features) == 6
    assert Config().features == (
        "Open",
        "High",
        "Low",
        "Medium",
        "Vol.",
        "Change %",
    )


def test_window_candidates():
    assert Config().window_candidates == (5, 21, 42)


def test_test_share_is_twenty_percent():
    cfg = Config()

    assert abs(1 - cfg.train_frac - 0.2) < 1e-12
    # The 80% region splits into 72% train and 8% validation.
    assert cfg.train_frac * (1 - cfg.val_frac_of_train) == pytest.approx(0.72)
    assert cfg.train_frac * cfg.val_frac_of_train == pytest.approx(0.08)


def test_default_config_equals_config():
    assert default_config() == Config()
