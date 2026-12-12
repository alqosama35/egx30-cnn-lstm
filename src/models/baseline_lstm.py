"""Baseline LSTM from the project proposal and Song & Choi (2023) Sec. 4.1.

The benchmark is deliberately simpler than the paper's CNN-LSTM: a single
LSTM layer over the whole input window, its last hidden state fed directly to
a one-unit ReLU output. It keeps the main model's windows, split, optimiser
and Huber loss so the comparison isolates the architecture.
"""

from typing import TYPE_CHECKING

from src.config import Config

if TYPE_CHECKING:  # pragma: no cover - only for type checkers
    import tensorflow as tf


def build_baseline(m: int, n_features: int, cfg: Config) -> "tf.keras.Model":
    """Build the compiled baseline LSTM for windows of shape (m, n_features)."""
    if m < 1 or n_features < 1:
        raise ValueError(f"m and n_features must be >= 1, got m={m}, n_features={n_features}")

    # Imported lazily so importing this module does not pull in TensorFlow.
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(m, n_features)),
            # No return_sequences: only the last hidden state reaches the output.
            tf.keras.layers.LSTM(units=cfg.lstm_units, activation="tanh"),
            tf.keras.layers.Dense(units=1, activation="relu"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=tf.keras.losses.Huber(),
        metrics=["mae"],
    )
    return model
