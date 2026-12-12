"""CNN-LSTM model from Song & Choi (2023), Table 1 and Sec. 3.1.1.

The paper describes a one-step-ahead forecaster: a causal Conv1D over the
input window, its last hidden state fed to an LSTM, then batch normalisation,
dropout and a single ReLU output unit. Keras defaults supply the paper's
Glorot-Xavier initialisation.
"""

from src.config import Config


def build_cnn_lstm(
    m: int, n_features: int, cfg: Config, output_activation: str = "relu"
):
    """Build the compiled CNN-LSTM for windows of shape (m, n_features).

    ``output_activation`` defaults to the original paper's ``"relu"``. WP-D
    passes ``"linear"`` with the signed next-day-change target: a ReLU output
    cannot predict a negative change, so the target and activation change
    together as one modification.
    """
    if m < 1 or n_features < 1:
        raise ValueError(f"m and n_features must be >= 1, got m={m}, n_features={n_features}")
    if output_activation not in ("relu", "linear"):
        raise ValueError(
            "output_activation must be 'relu' or 'linear'; "
            f"got {output_activation!r}"
        )

    # Imported lazily so importing this module does not pull in TensorFlow.
    import tensorflow as tf

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(m, n_features)),
            tf.keras.layers.Conv1D(
                filters=cfg.conv_filters,
                kernel_size=cfg.conv_kernel,
                strides=1,
                padding="causal",
                activation="relu",
            ),
            tf.keras.layers.LSTM(units=cfg.lstm_units, activation="tanh"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dropout(rate=cfg.dropout),
            tf.keras.layers.Dense(units=1, activation=output_activation),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=tf.keras.losses.Huber(),
        metrics=["mae"],
    )
    return model
