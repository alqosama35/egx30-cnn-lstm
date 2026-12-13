"""Draw actual vs predicted test prices from one saved run. No training."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import config
import data


def main():
    parser = argparse.ArgumentParser(description="Plot a saved run on the test period.")
    parser.add_argument("--run", default="results/cnn_lstm_m21_s0")
    parser.add_argument("--csv", default=config.CSV)
    parser.add_argument("--out", default="docs/figures/actual_vs_predicted.png")
    args = parser.parse_args()

    run = Path(args.run)
    metrics_file = run / "test_final.json"
    if not metrics_file.exists():
        metrics_file = run / "val_metrics.json"
    info = json.loads(metrics_file.read_text(encoding="utf-8"))
    delta = info["model"] == "cnn_lstm_delta"
    prepared = data.prepare(args.csv, int(info["m"]), delta=delta)

    import tensorflow as tf

    net = tf.keras.models.load_model(run / "weights.keras")
    test = prepared["test"]
    predicted = np.asarray(net.predict(test["x_scaled"], verbose=0), dtype=float).reshape(-1)
    price = data.unscale_y(prepared["scaler"], predicted)
    if delta:
        price = test["last_close"] + price              # add today's close back

    diff = test["y"] - price
    print("MAE", np.mean(np.abs(diff)))
    print("RMSE", np.sqrt(np.mean(diff * diff)))
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(test["dates"], test["y"], color="black", label="Actual")
    ax.plot(test["dates"], price, color="red", label="Predicted")
    ax.set(xlabel="Date", ylabel="Price", title=f"{info['model']}, m={info['m']}")
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
