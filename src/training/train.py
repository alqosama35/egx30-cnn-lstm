"""WP08: deterministic, early-stopped training loop shared by both models.

The paper trains without shuffling (the samples are chronological), early
stops on validation loss and keeps the best weights. This module deliberately
never accepts test arrays: evaluation on test data happens elsewhere, once.
"""

from __future__ import annotations

import json
import os
import random
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from src.config import Config

if TYPE_CHECKING:  # pragma: no cover - only for type checkers
    import tensorflow as tf


def set_seeds(seed: int) -> None:
    """Seed Python, NumPy and TensorFlow, and request deterministic ops.

    The environment variables are set *before* TensorFlow is imported/used so
    that its deterministic-op handling sees them. TensorFlow is imported
    lazily to keep importing this module cheap.
    """
    os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
    os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")

    random.seed(seed)
    np.random.seed(seed)

    import tensorflow as tf

    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        # Older TensorFlow builds may lack the API or have it already applied.
        pass


def train_model(
    model: "tf.keras.Model",
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    cfg: Config,
    seed: int,
    checkpoint_path: Path | None = None,
) -> tuple["tf.keras.Model", dict]:
    """Fit ``model`` on train/validation arrays and return its history.

    Batches are not shuffled: the data is time ordered and the paper does not
    shuffle. Early stopping monitors validation loss and restores the best
    weights. Test data is intentionally absent from this signature.
    """
    X_train = np.asarray(X_train)
    y_train = np.asarray(y_train)
    X_val = np.asarray(X_val)
    y_val = np.asarray(y_val)

    if X_train.shape[0] == 0:
        raise ValueError("X_train has zero samples")
    if X_val.shape[0] == 0:
        raise ValueError("X_val has zero samples")
    if y_train.shape[0] != X_train.shape[0]:
        raise ValueError(
            f"y_train has {y_train.shape[0]} samples but X_train has {X_train.shape[0]}"
        )
    if y_val.shape[0] != X_val.shape[0]:
        raise ValueError(
            f"y_val has {y_val.shape[0]} samples but X_val has {X_val.shape[0]}"
        )

    set_seeds(seed)

    import tensorflow as tf

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=cfg.patience,
            restore_best_weights=True,
        )
    ]
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            tf.keras.callbacks.ModelCheckpoint(
                filepath=str(checkpoint_path),
                monitor="val_loss",
                save_best_only=True,
            )
        )

    fitted = model.fit(
        X_train,
        y_train,
        batch_size=cfg.batch_size,
        epochs=cfg.max_epochs,
        shuffle=False,
        validation_data=(X_val, y_val),
        callbacks=callbacks,
        verbose=0,
    )

    raw = fitted.history
    history = {
        "loss": [float(value) for value in raw.get("loss", [])],
        "val_loss": [float(value) for value in raw.get("val_loss", [])],
        "mae": [float(value) for value in raw.get("mae", [])],
        "val_mae": [float(value) for value in raw.get("val_mae", [])],
    }

    val_loss = history["val_loss"]
    history["epochs_run"] = len(history["loss"])
    history["best_epoch"] = int(np.argmin(val_loss)) + 1 if val_loss else 0
    history["best_val_loss"] = float(min(val_loss)) if val_loss else float("nan")

    return model, history


def save_history(history: dict, path: Path) -> None:
    """Write a training history as JSON, creating parent directories."""
    payload = {}
    for key, value in history.items():
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, (list, tuple)):
            payload[key] = [float(item) for item in value]
        elif isinstance(value, (bool, np.bool_)):
            payload[key] = bool(value)
        elif isinstance(value, (int, np.integer)):
            payload[key] = int(value)
        elif isinstance(value, (float, np.floating)):
            payload[key] = float(value)
        else:
            payload[key] = value

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")
