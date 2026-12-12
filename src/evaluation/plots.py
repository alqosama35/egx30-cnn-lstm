"""Report figures for training and test evaluation (WP10).

Two figures are produced for each run:

* ``plot_loss_curves`` -- training and validation loss per epoch, with the
  best-validation epoch marked.
* ``plot_actual_vs_predicted`` -- actual and predicted values over the test
  period.

Only matplotlib is used. The non-interactive ``Agg`` backend is selected before
``pyplot`` is imported so the functions can run on a headless machine (tests,
CI, the experiment runner). Every function closes its figure before
returning so repeated calls in one process do not accumulate open figures.

Paths are returned unchanged (as ``pathlib.Path``) to make chaining easy:

    png = plot_loss_curves(history, run_dir / "loss.png")
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

# Must be set before pyplot is imported. Agg is a non-interactive backend.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402  (backend must be set first)

__all__ = ["plot_loss_curves", "plot_actual_vs_predicted"]


def _prepare_output(out_path) -> Path:
    """Coerce ``out_path`` to :class:`Path` and create its parent directories."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def plot_loss_curves(history: dict, out_path: Path) -> Path:
    """Plot training and validation loss and mark the best epoch.

    Parameters
    ----------
    history:
        Mapping with ``"loss"`` and ``"val_loss"`` (one value per epoch) and
        ``"best_epoch"`` (1-based index of the best validation epoch).
    out_path:
        Destination PNG. Parent directories are created when missing.

    Returns
    -------
    pathlib.Path
        ``out_path`` as a :class:`Path`.
    """
    loss = list(history["loss"])
    val_loss = list(history["val_loss"])
    if len(loss) != len(val_loss):
        raise ValueError(
            "history['loss'] and history['val_loss'] must have the same length, "
            f"got {len(loss)} and {len(val_loss)}"
        )

    epochs = range(1, len(loss) + 1)
    path = _prepare_output(out_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    try:
        ax.plot(epochs, loss, label="Training loss")
        ax.plot(epochs, val_loss, label="Validation loss")

        best_epoch = history.get("best_epoch")
        if best_epoch is not None and 1 <= int(best_epoch) <= len(loss):
            ax.axvline(
                int(best_epoch),
                color="grey",
                linestyle="--",
                linewidth=1.0,
                label=f"Best epoch ({int(best_epoch)})",
            )

        ax.set_title("Training and validation loss")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.legend()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)

    return path


def plot_actual_vs_predicted(dates, y_true, y_pred, out_path: Path, title: str) -> Path:
    """Plot actual and predicted values over the test period.

    Parameters
    ----------
    dates:
        One date per test sample (any type matplotlib accepts on the x-axis).
    y_true, y_pred:
        Actual and predicted values; must have the same length.
    out_path:
        Destination PNG. Parent directories are created when missing.
    title:
        Figure title, e.g. ``"CNN-LSTM, m=21"``.

    Returns
    -------
    pathlib.Path
        ``out_path`` as a :class:`Path`.
    """
    y_true = list(y_true)
    y_pred = list(y_pred)
    if len(y_true) != len(y_pred):
        raise ValueError(
            "y_true and y_pred must have the same length, "
            f"got {len(y_true)} and {len(y_pred)}"
        )
    if len(dates) != len(y_true):
        raise ValueError(
            "dates must have one entry per value, "
            f"got {len(dates)} dates and {len(y_true)} values"
        )

    path = _prepare_output(out_path)

    fig, ax = plt.subplots(figsize=(10, 5))
    try:
        ax.plot(dates, y_true, color="black", label="Actual")
        ax.plot(dates, y_pred, color="red", label="Predicted")

        ax.set_title(title)
        ax.set_xlabel("Date")
        ax.set_ylabel("Value")
        ax.legend()
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(path, dpi=150)
    finally:
        plt.close(fig)

    return path
