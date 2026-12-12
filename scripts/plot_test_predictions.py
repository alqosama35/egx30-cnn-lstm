"""Plot actual versus predicted EGX 30 closes over the test period (WP-C).

The figure is produced from the saved weights and scaler of completed runs; the
script never trains and never prints or records test metrics (the only numeric
recomputation is an internal assertion that the saved weights reproduce the
recorded test RMSE). It writes only PNG files and refuses any output directory
outside ``results/figures/``.

Usage::

    .venv/bin/python scripts/plot_test_predictions.py
    .venv/bin/python scripts/plot_test_predictions.py --seeds 0 1 2 3 4

Defaults plot seed 0 (``cnn_lstm``, ``m=5``) to
``results/figures/egx_cnn_lstm_m5_s0_actual_vs_pred.png``. With several seeds,
the per-seed figures are written plus ``egx_<model>_m<m>_all_seeds.png`` holding
the mean prediction over those seeds.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - only for direct CLI use
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import Config, default_config  # noqa: E402
from src.evaluation.plots import plot_actual_vs_predicted  # noqa: E402
from src.inference import load_run, load_test_windows, predict_price  # noqa: E402

#: Recomputing the reported test RMSE from the saved weights must agree with
#: ``test_final.json`` to this relative tolerance (sanity check, risk R1).
RMSE_RTOL = 1e-3


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the plotting script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/plot_test_predictions.py",
        description=(
            "Plot actual versus predicted EGX 30 closes over the test period "
            "from saved weights (never trains, writes PNG only)."
        ),
    )
    parser.add_argument(
        "--model",
        choices=("cnn_lstm", "baseline"),
        default="cnn_lstm",
        help="saved run model name (default: cnn_lstm)",
    )
    parser.add_argument(
        "--m",
        type=int,
        choices=(5, 21, 42),
        default=5,
        help="look-back window of the saved run (default: 5)",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[0],
        help="seed(s) to plot; several seeds also write a mean-prediction figure",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="raw CSV path (default: config.raw_csv)",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="artifact root holding the runs (default: config.results_dir)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="figure directory; must be inside <results-dir>/figures",
    )
    return parser


def figures_root(results_dir: Path | str | None = None) -> Path:
    """Return the only permitted output root, ``<results-dir>/figures``."""
    if results_dir is None:
        root = Path(default_config().results_dir)
    else:
        root = Path(results_dir)
    if not root.is_absolute():
        root = _REPO_ROOT / root
    return (root / "figures").resolve()


def ensure_inside_figures(out_dir: Path | str, root: Path | str) -> Path:
    """Return ``out_dir`` resolved, refusing anything outside ``root``."""
    resolved_root = Path(root).resolve()
    resolved = Path(out_dir).resolve()
    if resolved != resolved_root and resolved_root not in resolved.parents:
        raise ValueError(
            f"refusing to write outside {resolved_root}: {resolved}"
        )
    return resolved


def run_name(model: str, m: int, seed: int) -> str:
    """Return the per-run directory name used by the experiment runner."""
    return f"{model}_m{m}_s{seed}"


def _check_against_final(
    run_dir: Path, y_true: np.ndarray, y_pred: np.ndarray
) -> None:
    """Assert the recomputed test RMSE matches the recorded one (no output).

    The values are never printed or saved; a mismatch means the saved weights
    are not those that produced ``test_final.json`` and the script stops.
    """
    final_path = Path(run_dir) / "test_final.json"
    if not final_path.is_file():
        return
    with final_path.open(encoding="utf-8") as handle:
        expected = float(json.load(handle)["metrics"]["price"]["RMSE"])
    residual = np.asarray(y_true, dtype=np.float64) - np.asarray(
        y_pred, dtype=np.float64
    )
    recomputed = float(np.sqrt(np.mean(np.square(residual))))
    if not np.isclose(recomputed, expected, rtol=RMSE_RTOL, atol=0.0):
        raise RuntimeError(
            f"Sanity check failed: the RMSE recomputed from {run_dir} does not "
            f"match the recorded test RMSE in {final_path} within rtol="
            f"{RMSE_RTOL}. The saved weights may not be those that were "
            "evaluated; refusing to write the figure."
        )


def predict_run(run_dir: Path | str, windows: dict[str, Any]) -> np.ndarray:
    """Load one run, predict its test windows and run the internal check."""
    model, scaler = load_run(run_dir)
    predictions = predict_price(model, scaler, windows["x"])
    _check_against_final(Path(run_dir), windows["y_true"], predictions)
    return predictions


def write_plot(
    windows: dict[str, Any],
    predictions: np.ndarray,
    out_path: Path | str,
    title: str,
) -> Path:
    """Write one actual-versus-predicted PNG and return its path."""
    return plot_actual_vs_predicted(
        windows["dates"], windows["y_true"], predictions, Path(out_path), title
    )


def plot_run(
    run_dir: Path | str,
    windows: dict[str, Any],
    out_path: Path | str,
    title: str,
) -> tuple[Path, np.ndarray]:
    """Predict one saved run and write its figure; returns ``(path, preds)``."""
    predictions = predict_run(run_dir, windows)
    path = write_plot(windows, predictions, out_path, title)
    return path, predictions


def _title(model: str, m: int, seed: int) -> str:
    return f"EGX 30 {model}, m={m}, seed={seed}: actual vs predicted (test period)"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the plotting CLI and return the process exit code."""
    args = build_parser().parse_args(argv)

    cfg: Config = default_config()
    csv_path = (
        Path(args.csv)
        if args.csv is not None
        else _REPO_ROOT / Path(cfg.raw_csv)
    )
    results_dir = (
        Path(args.results_dir)
        if args.results_dir is not None
        else _REPO_ROOT / Path(cfg.results_dir)
    )
    if not results_dir.is_absolute():
        results_dir = _REPO_ROOT / results_dir
    root = figures_root(results_dir)
    out_dir = root if args.out_dir is None else Path(args.out_dir)
    try:
        out_dir = ensure_inside_figures(out_dir, root)
    except ValueError as exc:
        sys.stderr.write(str(exc).rstrip("\n") + "\n")
        return 2

    if not csv_path.is_file():
        sys.stderr.write(f"Raw CSV not found: {csv_path}\n")
        return 1

    windows = load_test_windows(csv_path, args.m, cfg)

    per_seed: list[np.ndarray] = []
    for seed in args.seeds:
        run_dir = results_dir / run_name(args.model, args.m, seed)
        if not (run_dir / "weights.keras").is_file():
            sys.stderr.write(
                f"Saved weights not found: {run_dir / 'weights.keras'} "
                "(*.keras is gitignored; regenerate the run first)\n"
            )
            return 1
        out_path = (
            out_dir / f"egx_{args.model}_m{args.m}_s{seed}_actual_vs_pred.png"
        )
        path, predictions = plot_run(
            run_dir, windows, out_path, _title(args.model, args.m, seed)
        )
        per_seed.append(predictions)
        print(f"wrote {path}")

    if len(per_seed) > 1:
        mean_prediction = np.mean(np.vstack(per_seed), axis=0)
        out_path = out_dir / f"egx_{args.model}_m{args.m}_all_seeds.png"
        path = write_plot(
            windows,
            mean_prediction,
            out_path,
            f"EGX 30 {args.model}, m={args.m}: actual vs mean prediction over "
            f"seeds {', '.join(str(seed) for seed in args.seeds)} (test period)",
        )
        print(f"wrote {path}")

    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
