"""Tests for the WP06 CNN-LSTM model."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import numpy as np
import pytest
import tensorflow as tf

from src.config import Config
from src.models.cnn_lstm import build_cnn_lstm


def _layers(model):
    return [layer for layer in model.layers if not isinstance(layer, tf.keras.layers.InputLayer)]


def test_input_and_output_shapes():
    model = build_cnn_lstm(5, 6, Config())

    assert model.input_shape == (None, 5, 6)
    assert model.output_shape == (None, 1)


def test_layer_order():
    model = build_cnn_lstm(5, 6, Config())
    layers = _layers(model)

    expected = [
        tf.keras.layers.Conv1D,
        tf.keras.layers.LSTM,
        tf.keras.layers.BatchNormalization,
        tf.keras.layers.Dropout,
        tf.keras.layers.Dense,
    ]
    assert [type(layer) for layer in layers] == expected


def test_conv1d_configuration():
    model = build_cnn_lstm(5, 6, Config())
    conv = _layers(model)[0]

    assert conv.filters == 32
    assert tuple(conv.kernel_size) == (3,)
    assert tuple(conv.strides) == (1,)
    assert conv.padding == "causal"
    assert conv.get_config()["activation"] == "relu"


def test_lstm_configuration():
    model = build_cnn_lstm(5, 6, Config())
    lstm = _layers(model)[1]

    assert lstm.units == 128
    assert lstm.get_config()["activation"] == "tanh"
    assert lstm.return_sequences is False


def test_dropout_and_dense_configuration():
    model = build_cnn_lstm(5, 6, Config())
    dropout = _layers(model)[3]
    dense = _layers(model)[4]

    assert dropout.rate == 0.2
    assert dense.units == 1
    assert dense.get_config()["activation"] == "relu"


def test_optimizer_and_loss():
    model = build_cnn_lstm(5, 6, Config())

    # Keras stores the rate as float32, so compare approximately.
    assert float(model.optimizer.learning_rate) == pytest.approx(0.0005)
    loss = model.loss
    assert isinstance(loss, tf.keras.losses.Huber) or "huber" in getattr(loss, "name", "").lower()


@pytest.mark.parametrize("m, n_features", [(0, 6), (5, 0)])
def test_invalid_dimensions_raise(m, n_features):
    with pytest.raises(ValueError):
        build_cnn_lstm(m, n_features, Config())


def test_forward_pass_shape_and_finiteness():
    model = build_cnn_lstm(5, 6, Config())
    x = np.random.default_rng(0).random((4, 5, 6), dtype=np.float32)

    y = np.asarray(model(x, training=False))

    assert y.shape == (4, 1)
    assert np.all(np.isfinite(y))


@pytest.mark.parametrize("m", [5, 21, 42])
def test_window_lengths_build(m):
    model = build_cnn_lstm(m, 6, Config())

    assert model.input_shape == (None, m, 6)
    assert model.output_shape == (None, 1)
