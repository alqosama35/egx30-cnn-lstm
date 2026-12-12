"""Tests for the WP10 plotting helpers."""

import datetime as dt

import pytest

from src.evaluation.plots import plot_actual_vs_predicted, plot_loss_curves

PNG_MAGIC = b"\x89PNG"


def _history(n_epochs=5):
    return {
        "loss": [1.0, 0.8, 0.6, 0.5, 0.45][:n_epochs],
        "val_loss": [1.1, 0.9, 0.7, 0.75, 0.8][:n_epochs],
        "best_epoch": 3,
    }


def test_plot_loss_curves_writes_png(tmp_path):
    out = tmp_path / "loss.png"

    returned = plot_loss_curves(_history(), out)

    assert returned == out
    assert out.exists()
    data = out.read_bytes()
    assert len(data) > 0
    assert data.startswith(PNG_MAGIC)


def test_plot_actual_vs_predicted_writes_png(tmp_path):
    start = dt.date(2025, 1, 1)
    dates = [start + dt.timedelta(days=i) for i in range(30)]
    y_true = [100.0 + i for i in range(30)]
    y_pred = [101.0 + i for i in range(30)]
    out = tmp_path / "pred.png"

    returned = plot_actual_vs_predicted(dates, y_true, y_pred, out, "CNN-LSTM, m=21")

    assert returned == out
    assert out.exists()
    data = out.read_bytes()
    assert len(data) > 0
    assert data.startswith(PNG_MAGIC)


def test_length_mismatch_raises(tmp_path):
    dates = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(30)]

    with pytest.raises(ValueError):
        plot_actual_vs_predicted(
            dates, [1.0] * 30, [1.0] * 29, tmp_path / "pred.png", "mismatch"
        )


def test_parent_directories_are_created(tmp_path):
    loss_out = tmp_path / "nested" / "run" / "loss.png"
    pred_out = tmp_path / "nested" / "run" / "pred.png"
    dates = [dt.date(2025, 1, 1) + dt.timedelta(days=i) for i in range(5)]

    plot_loss_curves(_history(), loss_out)
    plot_actual_vs_predicted(
        dates, [1.0] * 5, [2.0] * 5, pred_out, "m=5"
    )

    assert loss_out.exists()
    assert pred_out.exists()
