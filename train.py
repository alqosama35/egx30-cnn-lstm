"""Train one model and write its run directory. Test is evaluated only with --test."""

import os

# TensorFlow reads these when it is first imported, so set them before imports.
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("TF_CUDNN_DETERMINISTIC", "1")

import argparse, json, random, sys
from pathlib import Path

import numpy as np
import tensorflow as tf

import config, data, model

def set_seeds(seed):
    """Seed Python, NumPy and TensorFlow, and ask for deterministic operations."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    try:
        tf.config.experimental.enable_op_determinism()
    except (AttributeError, RuntimeError):
        pass

def errors(true, predicted):
    diff = np.asarray(true, float).reshape(-1) - np.asarray(predicted, float).reshape(-1)
    mse = float(np.mean(diff * diff))
    return {"MAE": float(np.mean(np.abs(diff))), "MSE": mse, "RMSE": float(np.sqrt(mse))}

def scores(scaler, predicted, true_price, true_scaled, last_close=None):
    """Price- and scaled-scale metrics; delta adds today's close back first."""
    if scaler["delta_std"] is not None:
        price = np.asarray(last_close, float) + data.unscale_y(scaler, predicted)
        return {"price": errors(true_price, price),
                "scaled": errors(data.scale_price(scaler, true_price), data.scale_price(scaler, price))}
    return {"price": errors(true_price, data.unscale_y(scaler, predicted)),
            "scaled": errors(true_scaled, predicted)}

def save_json(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def save_loss_plot(loss, val_loss, best_epoch, path):
    """Draw the two loss curves and mark the best validation epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(loss, label="Training loss")
    ax.plot(val_loss, label="Validation loss")
    ax.axvline(best_epoch - 1, color="grey", linestyle="--", label=f"Best epoch ({best_epoch})")
    ax.set(xlabel="Epoch", ylabel="Loss", title="Training and validation loss")
    ax.legend()
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)

def main():
    parser = argparse.ArgumentParser(description="Train the EGX 30 next-day model.")
    parser.add_argument("--model", choices=("cnn_lstm", "baseline"), required=True)
    parser.add_argument("--m", type=int, default=config.M)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--delta", action="store_true", help="predict the next-day change")
    parser.add_argument("--scale-all", action="store_true", help="fit the scaler on every row")
    parser.add_argument("--test", action="store_true", help="evaluate the test period once")
    parser.add_argument("--csv", default=config.CSV)
    parser.add_argument("--out", default=None)
    parser.add_argument("--epochs", type=int, default=config.EPOCHS)
    args = parser.parse_args()

    name = "cnn_lstm_delta" if args.delta else args.model
    out = Path(args.out) if args.out else Path("results/bonus" if args.delta else "results")
    run = out / f"{name}_m{args.m}_s{args.seed}"
    if args.test and (run / "test_final.json").exists():
        sys.exit(f"Refusing to run again: {run / 'test_final.json'} already exists")

    prepared = data.prepare(args.csv, args.m, delta=args.delta, scale_all=args.scale_all)
    run.mkdir(parents=True, exist_ok=True)
    features = prepared["train"]["x_scaled"].shape[-1]

    # Seed before building for the initial weights, again before fit for the same start state.
    set_seeds(args.seed)
    if name == "baseline":
        net = model.baseline(args.m, features)
    else:
        net = model.cnn_lstm(args.m, features, "linear" if args.delta else "relu")

    set_seeds(args.seed)
    fitted = net.fit(
        prepared["train"]["x_scaled"],
        prepared["train"]["y_scaled"],
        validation_data=(prepared["val"]["x_scaled"], prepared["val"]["y_scaled"]),
        batch_size=config.BATCH,
        epochs=args.epochs,
        shuffle=False,
        verbose=0,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PATIENCE, restore_best_weights=True),
            tf.keras.callbacks.ModelCheckpoint(str(run / "weights.keras"), monitor="val_loss", save_best_only=True),
        ],
    )

    loss = [float(value) for value in fitted.history["loss"]]
    val_loss = [float(value) for value in fitted.history["val_loss"]]
    best_epoch = int(np.argmin(val_loss)) + 1
    save_json({"loss": loss, "val_loss": val_loss}, run / "history.json")
    save_loss_plot(loss, val_loss, best_epoch, run / "loss.png")

    split = "test" if args.test else "val"
    predicted = np.asarray(net.predict(prepared[split]["x_scaled"], verbose=0), dtype=float).reshape(-1)
    metrics = scores(prepared["scaler"], predicted, prepared[split]["y"],
                     prepared[split]["y_scaled"], prepared[split]["last_close"])
    result = {"model": name, "m": args.m, "seed": args.seed, "metrics": metrics,
              "best_epoch": best_epoch, "epochs_run": len(loss)}
    if args.test:
        save_json(result, run / "test_final.json")
        persistence = out / "persistence_test.json"
        if not persistence.exists():
            save_json(errors(prepared["test"]["y"], prepared["price"][prepared["test"]["idx"]]), persistence)
    else:
        save_json(result, run / "val_metrics.json")
    print(f"[{split}] {name} m={args.m} seed={args.seed} -> {run}")

if __name__ == "__main__":
    main()
