"""Diagnose why the delta-target variant collapsed to persistence (validation only).

The bonus variant trains on the scaled next-day change with a linear output,
but every saved run reached its best validation loss at epoch 1. This script
checks the earlier explanation ("effectively never trained, outputs near-zero
change") against the saved artifacts:

* load ``weights.keras`` and ``scaler.json`` for seeds 0-2 with
  :func:`src.inference.load_run`,
* rebuild the **validation** windows with
  :func:`src.run_experiment._prepare_train_val_data`, which is the validation
  path that drops the test branch before scaling or evaluation,
* compute the predicted and actual change, their correlation and sign
  agreement, and the reconstructed-price RMSE, and
* read the first 12 ``val_loss`` values from ``history.json``.

The script never trains, never evaluates the test split and writes nothing
under ``results/``. Its only output is ``docs/tables/bonus_mechanism.md``.

Usage::

    .venv/bin/python scripts/analyse_bonus_mechanism.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    # Running this file directly puts ``scripts/`` on sys.path, not the repo root.
    sys.path.insert(0, str(_REPO_ROOT))
DEFAULT_BONUS_DIR = _REPO_ROOT / "results" / "bonus"
DEFAULT_OUT = _REPO_ROOT / "docs" / "tables" / "bonus_mechanism.md"
DEFAULT_CSV = _REPO_ROOT / "data" / "raw" / "EGX_30_Historical_Data.csv"

M = 5
SEEDS: tuple[int, ...] = (0, 1, 2)
RMSE_TOLERANCE = 0.5
TRAJECTORY_EPOCHS = 12


# ---------------------------------------------------------------------------
# Pure helpers (tested without TensorFlow or saved weights)
# ---------------------------------------------------------------------------


def change_metrics(
    predicted_change: np.ndarray, actual_change: np.ndarray
) -> dict[str, float]:
    """Return summary statistics for a predicted and actual change series.

    Both inputs must be 1-D, finite and of equal length. The correlation is
    Pearson's r and is undefined when either series is constant, so a constant
    series raises ``ValueError``. Sign agreement counts a day as matching when
    ``sign(predicted) == sign(actual)``; the convention for zeros is therefore
    that two zeros match and a zero does not match a non-zero.
    """
    predicted = np.asarray(predicted_change, dtype=np.float64).reshape(-1)
    actual = np.asarray(actual_change, dtype=np.float64).reshape(-1)

    if predicted.shape != actual.shape:
        raise ValueError(
            "predicted_change and actual_change must have the same length; "
            f"got {predicted.size} and {actual.size}"
        )
    if predicted.size < 2:
        raise ValueError("at least two observations are required")
    if not np.isfinite(predicted).all() or not np.isfinite(actual).all():
        raise ValueError("change series must contain only finite values")
    if np.std(predicted) == 0.0 or np.std(actual) == 0.0:
        raise ValueError("correlation is undefined for a constant series")

    return {
        "mean_abs_predicted_change": float(np.mean(np.abs(predicted))),
        "mean_abs_actual_change": float(np.mean(np.abs(actual))),
        "mean_predicted_change": float(np.mean(predicted)),
        "std_predicted_change": float(np.std(predicted)),
        "correlation": float(np.corrcoef(predicted, actual)[0, 1]),
        "sign_agreement": float(np.mean(np.sign(predicted) == np.sign(actual))),
    }


def reconstruction_rmse(
    actual_price: np.ndarray, reconstructed_price: np.ndarray
) -> float:
    """Return the price-scale RMSE of reconstructed next-day closes."""
    actual = np.asarray(actual_price, dtype=np.float64).reshape(-1)
    reconstructed = np.asarray(reconstructed_price, dtype=np.float64).reshape(-1)
    if actual.shape != reconstructed.shape:
        raise ValueError(
            "actual_price and reconstructed_price must have the same length; "
            f"got {actual.size} and {reconstructed.size}"
        )
    if actual.size == 0:
        raise ValueError("at least one observation is required")
    return float(np.sqrt(np.mean((actual - reconstructed) ** 2)))


# ---------------------------------------------------------------------------
# Artifact loading (validation only)
# ---------------------------------------------------------------------------


def _read_json(path: Path) -> dict[str, Any]:
    """Read a JSON object."""
    with Path(path).open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return payload


def _load_validation_data(csv_path: Path) -> dict[str, Any]:
    """Return scaled validation arrays and their known closes.

    ``_prepare_train_val_data`` is the runner's validation-only path: it pops
    the test branch immediately after the chronological split, before scaling
    or evaluation. Nothing here reads a test target or prediction.
    """
    from src.config import default_config
    from src.run_experiment import _prepare_train_val_data

    return _prepare_train_val_data(
        Path(csv_path), default_config(), M, "train", "delta"
    )


def _same_scaler(stored: Any, rebuilt: Any) -> bool:
    """Return True when the stored and rebuilt scalers are numerically equal."""
    stored_dict = stored.to_dict()
    rebuilt_dict = rebuilt.to_dict()
    if set(stored_dict) != set(rebuilt_dict):
        return False
    for key, value in stored_dict.items():
        other = rebuilt_dict[key]
        if isinstance(value, str) or isinstance(other, str):
            if value != other:
                return False
            continue
        if not np.allclose(
            np.asarray(value, dtype=np.float64),
            np.asarray(other, dtype=np.float64),
        ):
            return False
    return True


def analyse_seed(
    seed: int, bonus_dir: Path, validation: dict[str, Any]
) -> dict[str, Any]:
    """Load one saved variant run and measure it on the validation windows."""
    from src.inference import load_run

    run_dir = Path(bonus_dir) / f"cnn_lstm_delta_m{M}_s{seed}"
    model, stored_scaler = load_run(run_dir)
    if not _same_scaler(stored_scaler, validation["scaler"]):
        raise ValueError(
            f"{run_dir}: stored scaler.json does not match the scaler rebuilt "
            "from the validation split"
        )

    predicted_scaled = np.asarray(
        model.predict(validation["x_val"], verbose=0), dtype=np.float64
    ).reshape(-1)
    predicted_change = stored_scaler.inverse_target(predicted_scaled)
    actual_change = np.asarray(validation["y_val"], dtype=np.float64) - np.asarray(
        validation["last_close_val"], dtype=np.float64
    )
    reconstructed_price = (
        np.asarray(validation["last_close_val"], dtype=np.float64)
        + predicted_change
    )

    metrics = change_metrics(predicted_change, actual_change)
    metrics["rmse_reconstructed"] = reconstruction_rmse(
        validation["y_val"], reconstructed_price
    )

    recorded = _read_json(run_dir / "val_metrics.json")
    metrics["rmse_recorded"] = float(recorded["metrics"]["price"]["RMSE"])
    metrics["rmse_difference"] = (
        metrics["rmse_reconstructed"] - metrics["rmse_recorded"]
    )

    history = _read_json(run_dir / "history.json")
    val_loss = [float(value) for value in history.get("val_loss", [])]
    metrics["val_loss"] = val_loss[:TRAJECTORY_EPOCHS]
    metrics["best_epoch"] = int(np.argmin(val_loss)) + 1 if val_loss else 0
    metrics["recorded_best_epoch"] = int(history.get("best_epoch", 0))
    metrics["epochs_run"] = int(history.get("epochs_run", len(val_loss)))
    return metrics


# ---------------------------------------------------------------------------
# Markdown report
# ---------------------------------------------------------------------------


def _fmt(value: float, digits: int = 2) -> str:
    """Format a float with thousands separators and a fixed number of digits."""
    return f"{value:,.{digits}f}"


def _table_number(value: float, digits: int = 2) -> str:
    """Format a metric without thousands separators for the per-seed table."""
    return f"{value:.{digits}f}"


def build_report(
    results: dict[int, dict[str, Any]], actual_negative_share: float,
    mean_validation_close: float
) -> str:
    """Return the Markdown report for the measured seeds."""
    lines: list[str] = [
        "# Why the delta variant did not help (validation diagnostics)",
        "",
        "Validation windows only: 240 windows per seed, the same split and "
        "train-only scaler as the saved runs. The script loads each "
        "`weights.keras` and `scaler.json`, rebuilds the validation windows, "
        "and reconstructs the price as `Price[t] + delta_hat`. No training was "
        "run and no test value was read or scored.",
        "",
        "Definitions: the predicted and actual change are next-day price "
        "changes in price units. Correlation is Pearson's r. Sign agreement is "
        "the share of days where the two signs match. Reconstructed RMSE is on "
        "the price scale and should reproduce the recorded `val_metrics.json` "
        "value.",
        "",
        "## Per-seed validation diagnosis",
        "",
        "| Seed | Mean abs predicted change | Mean abs actual change | "
        "Std predicted change | Correlation | Sign agreement | "
        "Reconstructed RMSE | Recorded RMSE | Difference | "
        "Mean signed predicted change |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for seed in SEEDS:
        row = results[seed]
        lines.append(
            "| "
            + " | ".join(
                (
                    str(seed),
                    _table_number(row["mean_abs_predicted_change"]),
                    _table_number(row["mean_abs_actual_change"]),
                    _table_number(row["std_predicted_change"]),
                    _table_number(row["correlation"], 3),
                    f"{100.0 * row['sign_agreement']:.1f}%",
                    _table_number(row["rmse_reconstructed"]),
                    _table_number(row["rmse_recorded"]),
                    _table_number(row["rmse_difference"], 3),
                    _table_number(row["mean_predicted_change"]),
                )
            )
            + " |"
        )

    max_rmse_diff = max(abs(results[seed]["rmse_difference"]) for seed in SEEDS)
    available_epochs = max(len(results[seed]["val_loss"]) for seed in SEEDS)
    lines.extend(
        [
            "",
            f"The actual validation change is negative on "
            f"{100.0 * actual_negative_share:.1f}% of days. A constant negative "
            f"prediction would therefore score exactly "
            f"{100.0 * actual_negative_share:.1f}% sign agreement.",
            "",
            "RMSE check: the largest absolute difference from the recorded "
            f"price RMSE is {_fmt(max_rmse_diff, 3)} "
            f"(tolerance {RMSE_TOLERANCE:g}); "
            + (
                "all seeds match."
                if all(
                    abs(results[seed]["rmse_difference"]) <= RMSE_TOLERANCE
                    for seed in SEEDS
                )
                else "**at least one seed does not match and needs review.**"
            ),
            "",
            "## Validation-loss trajectory (first "
            f"{TRAJECTORY_EPOCHS} epochs; {available_epochs} available)",
            "",
            "| Epoch | Seed 0 | Seed 1 | Seed 2 |",
            "|---:|---:|---:|---:|",
        ]
    )

    for epoch in range(available_epochs):
        cells = []
        for seed in SEEDS:
            values = results[seed]["val_loss"]
            cells.append(_fmt(values[epoch]) if epoch < len(values) else "-")
        lines.append(f"| {epoch + 1} | " + " | ".join(cells) + " |")

    best_epochs = ", ".join(
        f"{results[seed]['best_epoch']}" for seed in SEEDS
    )
    recorded_best = ", ".join(
        f"{results[seed]['recorded_best_epoch']}" for seed in SEEDS
    )
    lines.extend(
        [
            "",
            f"Epoch of the minimum val_loss (all {available_epochs} epochs): "
            f"{best_epochs}; recorded "
            f"`best_epoch` in `history.json`: {recorded_best}.",
            "",
            f"Mean validation close: {_fmt(mean_validation_close)}. The epoch-1 "
            f"val_loss is {_fmt(results[SEEDS[0]]['val_loss'][0])} for seed 0, "
            "the same order as the price level, not a change-scale loss. In the "
            "delta path `_prepare_train_val_data` returns `y_val` as the "
            "unscaled price level, and `main` passes it to `train_model`, so "
            "early stopping compares a scaled-change output with a price-level "
            "target. The loss rises after epoch 1, so the restored checkpoint is "
            "the first-epoch state.",
            "",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the diagnostic script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/analyse_bonus_mechanism.py",
        description=(
            "Measure the saved delta variant on validation windows and write "
            "docs/tables/bonus_mechanism.md. Never trains or evaluates test."
        ),
    )
    parser.add_argument(
        "--bonus-dir",
        type=Path,
        default=DEFAULT_BONUS_DIR,
        help="bonus artifact root (default: <repo>/results/bonus)",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_CSV,
        help="raw EGX CSV (default: <repo>/data/raw/EGX_30_Historical_Data.csv)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT,
        help="Markdown output (default: <repo>/docs/tables/bonus_mechanism.md)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the validation-only analysis and write the Markdown table."""
    args = build_parser().parse_args(argv)
    validation = _load_validation_data(Path(args.csv))

    actual_change = np.asarray(validation["y_val"], dtype=np.float64) - np.asarray(
        validation["last_close_val"], dtype=np.float64
    )
    actual_negative_share = float(np.mean(actual_change < 0.0))
    mean_validation_close = float(np.mean(validation["y_val"]))

    results = {
        seed: analyse_seed(seed, Path(args.bonus_dir), validation)
        for seed in SEEDS
    }

    for seed in SEEDS:
        row = results[seed]
        print(
            f"seed {seed}: |pred|={row['mean_abs_predicted_change']:.3f} "
            f"|actual|={row['mean_abs_actual_change']:.3f} "
            f"corr={row['correlation']:.5f} "
            f"sign={row['sign_agreement']:.3f} "
            f"rmse={row['rmse_reconstructed']:.4f} "
            f"(recorded {row['rmse_recorded']:.4f}, "
            f"diff {row['rmse_difference']:+.4f})"
        )
        if abs(row["rmse_difference"]) > RMSE_TOLERANCE:
            print(
                f"  WARNING: seed {seed} reconstructed RMSE differs from the "
                f"recorded value by more than {RMSE_TOLERANCE:g}"
            )

    report = build_report(results, actual_negative_share, mean_validation_close)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(report, encoding="utf-8")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via the CLI
    raise SystemExit(main())
