"""WP11: one-command experiment runner for the EGX 30 CNN-LSTM study.

Usage::

    python -m src.run_experiment --model {cnn_lstm,baseline} --m {5,21,42} \
        --seed N --stage {val,test} [--confirm-final] [--csv PATH] \
        [--out-dir PATH] [--epochs N] [--patience N] \
        [--scaler-scope {train,all}]

The pipeline is always: load and clean the CSV, build the configured features,
make ``m``-day windows, split chronologically, fit a ``FeatureScaler``, build
the requested model, and train with early stopping on the validation loss.
``--epochs`` and ``--patience`` exist only to keep the smoke tests fast; omit
them to use the values in :mod:`src.config`.

Scaling scope
-------------
``--scaler-scope train`` (the default) fits the ``FeatureScaler`` on the
training windows only, so validation and test values never influence the
scaling statistics (project deviation D-05).

``--scaler-scope all`` reproduces Song & Choi (2023, Sec. 3.2.1, Eq. 11): the
scaler is fitted on the feature rows and target values of the **whole** series
returned by :func:`src.data.features.build_features`, before windowing or
splitting, and is then applied to the train, validation and test windows. This
scope therefore uses test-period values in the scaling statistics. It exists
**only** to reproduce the paper's setup and any result produced with it must
disclose that test-period values were used for scaling.

Stages
------
``val``
    Trains, then evaluates **only** the train-free validation predictions. The
    validation helpers take train/validation arrays and never a test argument;
    the test branch of the split is discarded before scaling or evaluation.
    Writes ``history.json``, ``scaler.json``, ``loss.png``, ``run_info.json``,
    ``val_metrics.json`` and appends a row to ``<out-dir>/summary_val.csv``.

``test``
    Requires ``--confirm-final`` (and ``--m`` at the CLI level). Trains, then
    evaluates the test split once with the weights restored at the best
    validation epoch. Writes the same run artifacts plus the per-run
    ``test_final.json`` and, once per output directory, the training-free
    persistence baseline ``persistence_test.json``.

Single-test-evaluation rule
---------------------------
The canonical marker is the per-run file
``<out-dir>/<model>_m<m>_s<seed>/test_final.json``. The runner refuses to write
it (exit code 3) when:

* the legacy global ``<out-dir>/test_final.json`` exists;
* the per-run ``test_final.json`` already exists; or
* any ``test_final.json`` under ``<out-dir>`` lives in a directory named for
  the same run ``<model>_m<m>_s<seed>`` (a duplicate run of the same model,
  ``m`` and seed).

A missing ``--confirm-final`` on the ``test`` stage is rejected with exit code 2
before any data are loaded. Test metrics are never printed; the only stdout
line is the final one-line summary.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
import time
from dataclasses import fields, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.config import Config, default_config
from src.data.features import build_features
from src.data.loading import clean, load_raw
from src.data.scaling import FeatureScaler
from src.data.windows import chronological_split, make_windows
from src.evaluation.metrics import all_metrics
from src.evaluation.plots import plot_loss_curves
from src.models.baseline_lstm import build_baseline
from src.models.cnn_lstm import build_cnn_lstm
from src.training.train import save_history, set_seeds, train_model

SUMMARY_FIELDS: tuple[str, ...] = (
    "model",
    "m",
    "seed",
    "val_MAE_price",
    "val_RMSE_price",
    "val_MSE_price",
    "val_MAE_scaled",
    "val_RMSE_scaled",
    "val_MSE_scaled",
    "best_epoch",
    "epochs_run",
)
_REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the experiment runner."""
    parser = argparse.ArgumentParser(
        prog="python -m src.run_experiment",
        description="Train and evaluate the CNN-LSTM or baseline LSTM on EGX 30.",
    )
    parser.add_argument("--model", choices=("cnn_lstm", "baseline"), required=True)
    parser.add_argument("--m", type=int, choices=(5, 21, 42), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--stage", choices=("val", "test"), required=True)
    parser.add_argument(
        "--confirm-final",
        action="store_true",
        help="required for --stage test: acknowledge the single final test run",
    )
    parser.add_argument("--csv", type=Path, default=None, help="raw CSV path")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="artifact root (default: config.results_dir)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="override config.max_epochs (smoke tests only)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=None,
        help="override config.patience (smoke tests only)",
    )
    parser.add_argument(
        "--scaler-scope",
        choices=("train", "all"),
        default="train",
        help=(
            "fit the FeatureScaler on the train windows only (default) or on "
            "the whole series, as in the paper (uses test-period values; for "
            "reproduction only)"
        ),
    )
    return parser


# ---------------------------------------------------------------------------
# Small utilities (module-level, no global state)
# ---------------------------------------------------------------------------


def _utc_timestamp() -> str:
    """Return an ISO-8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def _refuse(message: str) -> None:
    """Write a refusal message to stderr without using ``print``."""
    sys.stderr.write(message.rstrip("\n") + "\n")
    sys.stderr.flush()


def _git_commit() -> str:
    """Return the current git commit hash, or ``"unknown"``."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    commit = result.stdout.strip()
    return commit or "unknown"


def _package_versions() -> dict[str, str]:
    """Return Python, TensorFlow and NumPy versions as strings."""
    import tensorflow as tf

    return {
        "python": platform.python_version(),
        "tensorflow": str(tf.__version__),
        "numpy": np.__version__,
    }


def _config_dict(cfg: Config) -> dict[str, Any]:
    """Return the config as a JSON-friendly dict with paths as strings."""
    payload: dict[str, Any] = {}
    for field in fields(cfg):
        value = getattr(cfg, field.name)
        if isinstance(value, Path):
            payload[field.name] = str(value)
        elif isinstance(value, tuple):
            payload[field.name] = list(value)
        else:
            payload[field.name] = value
    return payload


def _write_json(payload: dict[str, Any], path: Path) -> None:
    """Write ``payload`` as indented JSON, creating parent directories."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
        handle.write("\n")


def _run_name(model: str, m: int, seed: int) -> str:
    """Return the per-run directory name."""
    return f"{model}_m{m}_s{seed}"


# ---------------------------------------------------------------------------
# Data preparation
# ---------------------------------------------------------------------------


def _build_clean_windows(
    csv_path: Path, cfg: Config, m: int
) -> tuple[Any, dict[str, Any], np.ndarray, np.ndarray]:
    """Load, feature-build, window and split the data chronologically.

    The pre-window feature matrix and target are returned alongside the split so
    that ``--scaler-scope all`` can fit on the whole series.
    """
    clean_df = clean(load_raw(csv_path))
    features, target, dates = build_features(clean_df, cfg.features)
    xw, yw, idx = make_windows(features, target, m)
    split = chronological_split(xw, yw, idx, dates, cfg)
    return clean_df, split, features, target


def _fit_scaler(
    split: dict[str, Any],
    features: np.ndarray,
    target: np.ndarray,
    scaler_scope: str,
) -> FeatureScaler:
    """Fit a ``FeatureScaler`` according to the requested scope.

    ``train`` uses the training windows only (deviation D-05). ``all`` uses
    every row of ``X`` and every value of ``y`` from ``build_features``, which
    includes the test period and mirrors the paper's Eq. 11.
    """
    if scaler_scope == "all":
        return FeatureScaler().fit(features, target)
    if scaler_scope != "train":
        raise ValueError(f"unknown scaler scope: {scaler_scope!r}")
    train = split["train"]
    return FeatureScaler().fit(train["Xw"], train["yw"])


def _prepare_train_val_data(
    csv_path: Path, cfg: Config, m: int, scaler_scope: str = "train"
) -> dict[str, Any]:
    """Return scaled train/validation arrays only (never test arrays).

    ``chronological_split`` (required by the protocol) produces all three
    branches, so the test branch is dropped immediately, before scaling or any
    evaluation. No validation helper accepts a test argument. With
    ``scaler_scope="all"`` the scaler is still fitted on the whole series, as
    the paper does, so this opt-in scope does use test-period values.
    """
    clean_df, split, features, target = _build_clean_windows(csv_path, cfg, m)
    split.pop("test", None)

    train = split["train"]
    val = split["val"]

    scaler = _fit_scaler(split, features, target, scaler_scope)
    return {
        "scaler": scaler,
        "counts": {"train": int(len(train["yw"])), "val": int(len(val["yw"]))},
        "x_train": scaler.transform(train["Xw"]),
        "y_train": scaler.transform_target(train["yw"]),
        "x_val": scaler.transform(val["Xw"]),
        "y_val": np.asarray(val["yw"]),
        "y_val_scaled": scaler.transform_target(val["yw"]),
    }


def _prepare_test_data(
    csv_path: Path, cfg: Config, m: int, scaler_scope: str = "train"
) -> dict[str, Any]:
    """Return scaled train/validation/test arrays plus the price series."""
    clean_df, split, features, target = _build_clean_windows(csv_path, cfg, m)

    train = split["train"]
    val = split["val"]
    test = split["test"]

    scaler = _fit_scaler(split, features, target, scaler_scope)
    return {
        "scaler": scaler,
        "counts": {
            "train": int(len(train["yw"])),
            "val": int(len(val["yw"])),
            "test": int(len(test["yw"])),
        },
        "x_train": scaler.transform(train["Xw"]),
        "y_train": scaler.transform_target(train["yw"]),
        "x_val": scaler.transform(val["Xw"]),
        "y_val": np.asarray(val["yw"]),
        "y_val_scaled": scaler.transform_target(val["yw"]),
        "x_test": scaler.transform(test["Xw"]),
        "y_test": np.asarray(test["yw"]),
        "y_test_scaled": scaler.transform_target(test["yw"]),
        "test_idx": np.asarray(test["idx"]),
        "price": clean_df["Price"].to_numpy(dtype=np.float64),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def _predict_scaled(model: Any, x_values: np.ndarray) -> np.ndarray:
    """Predict on scaled inputs and return a 1-D array."""
    predictions = model.predict(x_values, verbose=0)
    return np.asarray(predictions, dtype=np.float64).reshape(-1)


def _evaluate_validation(
    model: Any,
    scaler: FeatureScaler,
    x_val: np.ndarray,
    y_val: np.ndarray,
    y_val_scaled: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute price- and scaled-scale metrics for validation predictions."""
    predicted_scaled = _predict_scaled(model, x_val)
    predicted_price = scaler.inverse_target(predicted_scaled)
    return {
        "price": all_metrics(np.asarray(y_val).reshape(-1), predicted_price),
        "scaled": all_metrics(
            np.asarray(y_val_scaled).reshape(-1), predicted_scaled
        ),
    }


def _evaluate_test(
    model: Any,
    scaler: FeatureScaler,
    x_test: np.ndarray,
    y_test: np.ndarray,
    y_test_scaled: np.ndarray,
) -> dict[str, dict[str, float]]:
    """Compute price- and scaled-scale metrics for test predictions."""
    predicted_scaled = _predict_scaled(model, x_test)
    predicted_price = scaler.inverse_target(predicted_scaled)
    return {
        "price": all_metrics(np.asarray(y_test).reshape(-1), predicted_price),
        "scaled": all_metrics(
            np.asarray(y_test_scaled).reshape(-1), predicted_scaled
        ),
    }


def _persistence_metrics(
    price: np.ndarray, target_idx: np.ndarray, y_test: np.ndarray
) -> dict[str, float]:
    """Score tomorrow-close = today-close on the price scale.

    ``target_idx`` holds the target row ``t`` of each test window, whose target
    is ``Price[t + 1]``; the persistence prediction is therefore ``Price[t]``.
    """
    price = np.asarray(price, dtype=np.float64)
    target_idx = np.asarray(target_idx, dtype=np.intp)
    predicted = price[target_idx]
    return all_metrics(np.asarray(y_test).reshape(-1), predicted)


# ---------------------------------------------------------------------------
# Artifacts
# ---------------------------------------------------------------------------


def _append_summary_val(
    path: Path,
    model: str,
    m: int,
    seed: int,
    metrics: dict[str, dict[str, float]],
    history: dict[str, Any],
) -> None:
    """Append one validation row to ``summary_val.csv``, writing a header first."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    price = metrics["price"]
    scaled = metrics["scaled"]
    row = {
        "model": model,
        "m": m,
        "seed": seed,
        "val_MAE_price": price["MAE"],
        "val_RMSE_price": price["RMSE"],
        "val_MSE_price": price["MSE"],
        "val_MAE_scaled": scaled["MAE"],
        "val_RMSE_scaled": scaled["RMSE"],
        "val_MSE_scaled": scaled["MSE"],
        "best_epoch": int(history.get("best_epoch", 0)),
        "epochs_run": int(history.get("epochs_run", 0)),
    }

    write_header = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def _existing_test_marker(out_dir: Path, run_name: str) -> Path | None:
    """Return an existing test marker for this run, honouring the refusal rule."""
    legacy = out_dir / "test_final.json"
    if legacy.exists():
        return legacy

    per_run = out_dir / run_name / "test_final.json"
    if per_run.exists():
        return per_run

    for candidate in out_dir.rglob("test_final.json"):
        if candidate.parent.name == run_name:
            return candidate
    return None


def _build_run_info(
    model: str,
    m: int,
    seed: int,
    stage: str,
    cfg: Config,
    counts: dict[str, int],
    wall_time: float,
    scaler_scope: str,
) -> dict[str, Any]:
    """Build the metadata written to ``run_info.json``."""
    versions = _package_versions()
    return {
        "model": model,
        "m": m,
        "seed": seed,
        "stage": stage,
        "scaler_scope": scaler_scope,
        "git_commit": _git_commit(),
        "python": versions["python"],
        "tensorflow": versions["tensorflow"],
        "numpy": versions["numpy"],
        "wall_time_seconds": float(wall_time),
        "timestamp_utc": _utc_timestamp(),
        "config": _config_dict(cfg),
        "split_counts": {name: int(value) for name, value in counts.items()},
    }


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run one experiment and return the process exit code."""
    args = build_parser().parse_args(argv)

    cfg = default_config()
    overrides: dict[str, Any] = {}
    if args.epochs is not None:
        overrides["max_epochs"] = args.epochs
    if args.patience is not None:
        overrides["patience"] = args.patience
    if overrides:
        cfg = replace(cfg, **overrides)

    csv_path = Path(args.csv) if args.csv is not None else Path(cfg.raw_csv)
    out_dir = Path(args.out_dir) if args.out_dir is not None else Path(cfg.results_dir)
    model_name: str = args.model
    m: int = args.m
    seed: int = args.seed
    stage: str = args.stage
    scaler_scope: str = args.scaler_scope
    run_dir = out_dir / _run_name(model_name, m, seed)

    if stage == "test":
        if not args.confirm_final:
            _refuse(
                "stage 'test' requires --confirm-final; refusing to evaluate the "
                "test split without an explicit acknowledgement"
            )
            return 2
        existing = _existing_test_marker(out_dir, run_dir.name)
        if existing is not None:
            _refuse(
                "refusing to overwrite an existing final test result: "
                f"{existing}"
            )
            return 3

    started = time.perf_counter()

    data = (
        _prepare_test_data(csv_path, cfg, m, scaler_scope)
        if stage == "test"
        else _prepare_train_val_data(csv_path, cfg, m, scaler_scope)
    )

    run_dir.mkdir(parents=True, exist_ok=True)
    n_features = int(data["x_train"].shape[-1])

    set_seeds(seed)
    if model_name == "cnn_lstm":
        model = build_cnn_lstm(m, n_features, cfg)
    else:
        model = build_baseline(m, n_features, cfg)

    model, history = train_model(
        model,
        data["x_train"],
        data["y_train"],
        data["x_val"],
        data["y_val"],
        cfg,
        seed,
        checkpoint_path=run_dir / "weights.keras",
    )

    save_history(history, run_dir / "history.json")
    _write_json(data["scaler"].to_dict(), run_dir / "scaler.json")
    plot_loss_curves(history, run_dir / "loss.png")

    if stage == "val":
        metrics = _evaluate_validation(
            model,
            data["scaler"],
            data["x_val"],
            data["y_val"],
            data["y_val_scaled"],
        )
        _write_json(
            {
                "model": model_name,
                "m": m,
                "seed": seed,
                "stage": "val",
                "metrics": metrics,
                "best_epoch": int(history.get("best_epoch", 0)),
                "epochs_run": int(history.get("epochs_run", 0)),
                "split_counts": data["counts"],
            },
            run_dir / "val_metrics.json",
        )
        _append_summary_val(
            out_dir / "summary_val.csv", model_name, m, seed, metrics, history
        )
    else:
        metrics = _evaluate_test(
            model,
            data["scaler"],
            data["x_test"],
            data["y_test"],
            data["y_test_scaled"],
        )
        persistence_path = out_dir / "persistence_test.json"
        if not persistence_path.exists():
            _write_json(
                _persistence_metrics(
                    data["price"], data["test_idx"], data["y_test"]
                ),
                persistence_path,
            )
        _write_json(
            {
                "model": model_name,
                "m": m,
                "seed": seed,
                "scaler_scope": scaler_scope,
                "metrics": metrics,
                "timestamp_utc": _utc_timestamp(),
                "run_info": str(run_dir / "run_info.json"),
                "best_epoch": int(history.get("best_epoch", 0)),
                "epochs_run": int(history.get("epochs_run", 0)),
            },
            run_dir / "test_final.json",
        )

    wall_time = time.perf_counter() - started
    _write_json(
        _build_run_info(
            model_name, m, seed, stage, cfg, data["counts"], wall_time, scaler_scope
        ),
        run_dir / "run_info.json",
    )

    print(f"[{stage}] {model_name} m={m} seed={seed} -> {run_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
