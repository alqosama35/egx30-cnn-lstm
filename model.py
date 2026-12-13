"""The two Keras models, built in the same layer order as the study."""

import tensorflow as tf

import config

def compile_model(net):
    """Adam with the configured learning rate, Huber loss, MAE for watching."""
    net.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=config.LR),
        loss=tf.keras.losses.Huber(),
        metrics=["mae"],
    )
    return net

def cnn_lstm(m, n_features, output="relu"):
    """Causal convolution, LSTM, batch norm, dropout, one output unit."""
    net = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(m, n_features)),
        tf.keras.layers.Conv1D(config.CONV_FILTERS, config.KERNEL, padding="causal", activation="relu"),
        tf.keras.layers.LSTM(config.LSTM_UNITS, activation="tanh"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(config.DROPOUT),
        tf.keras.layers.Dense(1, activation=output),
    ])
    return compile_model(net)

def baseline(m, n_features):
    """One LSTM over the window and a ReLU output; same optimiser and loss."""
    net = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(m, n_features)),
        tf.keras.layers.LSTM(config.LSTM_UNITS, activation="tanh"),
        tf.keras.layers.Dense(1, activation="relu"),
    ])
    return compile_model(net)
