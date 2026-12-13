"""Minimal Gradio demo: forecast the next close from the last 21 rows."""

import os

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

from pathlib import Path

import gradio as gr
import numpy as np

import config
import data

WEIGHTS = Path("results/cnn_lstm_m21_s0/weights.keras")
COMMAND = "python train.py --model cnn_lstm --m 21 --seed 0"


def forecast(uploaded):
    """Load the weights, scale the last 21 rows and predict tomorrow's close."""
    if not WEIGHTS.exists():
        return f"No saved weights at {WEIGHTS}.\n\nCreate them with:\n\n{COMMAND}"
    try:
        prepared = data.prepare(config.CSV, config.M)   # same scaler as the saved run
        rows = data.matrix(data.load(uploaded or config.CSV))
        window = data.scale_x(prepared["scaler"], rows[-config.M:][np.newaxis])
        import tensorflow as tf

        net = tf.keras.models.load_model(WEIGHTS)
        scaled = np.asarray(net.predict(window, verbose=0), dtype=float).reshape(-1)
        price = float(data.unscale_y(prepared["scaler"], scaled)[0])
    except Exception as error:
        return f"Could not predict: {error}"
    return f"Predicted next close: {price:,.2f}"


demo = gr.Interface(
    forecast,
    gr.File(label="CSV in the same format (optional)", type="filepath"),
    gr.Textbox(label="Next trading day"),
    title="EGX 30 next-close demo",
    description=f"Uses {WEIGHTS} and the last 21 rows. Leave the file empty for the repo CSV.",
)

if __name__ == "__main__":
    demo.launch()
