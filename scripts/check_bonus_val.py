"""Verify the WP-D2 bonus validation runs (validation set only).

This script is the gate between the bonus validation stage (WP-D2) and the
single disclosed bonus test pass (WP-D4). It reads

* ``results/bonus/cnn_lstm_delta_m5_s{0,1,2}/val_metrics.json`` -- the variant
  (delta target) validation runs, and
* ``results/summary_val.csv`` -- the original CNN-LSTM, ``m=5``, seeds 0-2
  validation rows,

checks that there are exactly three variant validation runs with the distinct
seeds 0, 1 and 2, and then writes ``results/bonus/summary_val.csv`` with one row
per run (``arm, seed, val_RMSE_price, val_MAE_price, val_RMSE_scaled,
val_MAE_scaled, best_epoch``).

Test-set guard
--------------
Before anything else the script refuses to run when any ``test_final.json``
exists anywhere under ``results/bonus/``. The guard must be consulted before
the bonus test stage is started: a ``test_final.json`` there means the test set
has already been evaluated and the selection table can no longer be treated as
validation-only. The guard runs first, so no summary is written when it fails.

Exit status is 0 when every check passes and 1 when any check fails (a missing
run, a duplicated seed, an unexpected extra run, a missing original row, a
``test_final.json`` under ``results/bonus/``, or a malformed metric).

Persistence on validation only
------------------------------
:func:`val_persistence_rmse` scores the naive "tomorrow = today" forecast on
validation close prices only. It accepts a single array of validation prices
and has no test-set input and no file access, so it cannot leak test data. The
current artifacts (``val_metrics.json`` and ``summary_val.csv``) do not carry
the validation actuals, so the helper is provided for the optional secondary
metric and is not invoked by ``main``.

Usage::

    .venv/bin/python scripts/check_bonus_val.py
    .venv/bin/python scripts/check_bonus_val.py --results-dir /tmp/results
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

ORIGINAL_MODEL = "cnn_lstm"
VARIANT_MODEL = "cnn_lstm_delta"
M = 5
SEEDS: tuple[int, ...] = (0, 1, 2)

SUMMARY_FIELDS: tuple[str, ...] = (
    "arm",
    "seed",
    "val_RMSE_price",
    "val_MAE_price",
    "val_RMSE_scaled",
    "val_MAE_scaled",
    "best_epoch",
)


class CheckError(Exception):
    """Raised when one of the WP-D2 validation checks fails."""


# ---------------------------------------------------------------------------
# Persistence baseline (validation inputs only)
# ---------------------------------------------------------------------------


def val_persistence_rmse(prices_val) -> float:
    """Return the naive persistence RMSE for validation close prices.

    The persistence forecast for day ``t`` is day ``t - 1``'s close, so the
    first price has no prediction and is dropped. The input must be a 1-D,
    finite sequence of at least two validation close prices; test prices are
    never accepted by this helper.
    """
    prices = np.asarray(prices_val, dtype=np.float64)
    if prices.ndim != 1:
        raise ValueError(f"prices_val must be 1-D, got ndim {prices.ndim}")
    if prices.size < 2:
        raise ValueError("prices_val must contain at least two validation prices")
    if not np.isfinite(prices).all():
        raise ValueError("prices_val must contain only finite values")
    diff = prices[1:] - prices[:-1]
    return float(np.sqrt(np.mean(diff * diff)))


# ---------------------------------------------------------------------------
# Loading and checks
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser (paths default to the repository layout)."""
    parser = argparse.ArgumentParser(
        prog="python scripts/check_bonus_val.py",
        description=(
            "Check the bonus (delta variant) validation runs and write "
            "results/bonus/summary_val.csv."
        ),
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_REPO_ROOT / "results",
        help="artifact root (default: <repo>/results)",
    )
    parser.add_argument(
        "--bonus-dir",
        type=Path,
        default=None,
        help="bonus artifact root (default: <results-dir>/bonus)",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help="original summary CSV (default: <results-dir>/summary_val.csv)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="output CSV (default: <bonus-dir>/summary_val.csv)",
    )
    return parser


def _fail(message: str) -> None:
    """Write one failure line to stderr."""
    sys.stderr.write(f"FAIL: {message.rstrip()}\n")
    sys.stderr.flush()


def find_test_markers(bonus_dir: Path) -> list[Path]:
    """Return every ``test_final.json`` under ``bonus_dir`` (test-set guard)."""
    if not bonus_dir.is_dir():
        return []
    return sorted(bonus_dir.rglob("test_final.json"))


def check_test_guard(bonus_dir: Path) -> None:
    """Refuse to continue when a bonus test result already exists."""
    markers = find_test_markers(bonus_dir)
    if markers:
        listed = ", ".join(str(path) for path in markers)
        raise CheckError(
            "test-set guard: test_final.json found under the bonus directory "
            f"({listed}); the validation table must be produced before the "
            "bonus test stage"
        )


def _read_json(path: Path) -> dict[str, Any]:
    """Load a JSON object or raise :class:`CheckError`."""
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except OSError as exc:
        raise CheckError(f"cannot read {path}: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise CheckError(f"invalid JSON in {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise CheckError(f"{path}: expected a JSON object")
    return payload


def _metric(
    payload: dict[str, Any], scale: str, name: str, path: Path
) -> float:
    """Return one finite metric value or raise :class:`CheckError`."""
    try:
        value = float(payload["metrics"][scale][name])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckError(
            f"{path}: missing or non-numeric metrics.{scale}.{name}"
        ) from exc
    if not math.isfinite(value):
        raise CheckError(f"{path}: metrics.{scale}.{name} is not finite")
    return value


def load_variant_runs(bonus_dir: Path) -> dict[int, dict[str, Any]]:
    """Load the three delta validation runs and verify their identity.

    There must be exactly three ``val_metrics.json`` files, in directories
    named ``cnn_lstm_delta_m5_s0``, ``..._s1`` and ``..._s2``; each payload must
    agree with its directory (model, ``m``, seed, stage).
    """
    if not bonus_dir.is_dir():
        raise CheckError(f"bonus results directory does not exist: {bonus_dir}")

    paths = sorted(bonus_dir.rglob("val_metrics.json"))
    expected_names = {f"{VARIANT_MODEL}_m{M}_s{seed}" for seed in SEEDS}
    found_names = {path.parent.name for path in paths}
    if len(paths) != len(SEEDS) or found_names != expected_names:
        raise CheckError(
            f"expected exactly {len(SEEDS)} variant validation runs "
            f"({', '.join(sorted(expected_names))}) under {bonus_dir}; "
            f"found {len(paths)}: {', '.join(sorted(found_names)) or 'none'}"
        )

    runs: dict[int, dict[str, Any]] = {}
    for path in paths:
        payload = _read_json(path)
        seed = payload.get("seed")
        if seed not in SEEDS:
            raise CheckError(f"{path}: unexpected seed {seed!r}")
        if payload.get("model") != VARIANT_MODEL:
            raise CheckError(
                f"{path}: expected model {VARIANT_MODEL!r}, "
                f"got {payload.get('model')!r}"
            )
        if payload.get("m") != M:
            raise CheckError(f"{path}: expected m={M}, got {payload.get('m')!r}")
        if payload.get("stage") != "val":
            raise CheckError(
                f"{path}: expected stage 'val', got {payload.get('stage')!r}"
            )
        if seed in runs:
            raise CheckError(f"{path}: duplicate validation run for seed {seed}")

        try:
            best_epoch = int(payload["best_epoch"])
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckError(f"{path}: missing or invalid best_epoch") from exc

        seed_int = int(seed)
        runs[seed_int] = {
            "seed": seed_int,
            "val_RMSE_price": _metric(payload, "price", "RMSE", path),
            "val_MAE_price": _metric(payload, "price", "MAE", path),
            "val_RMSE_scaled": _metric(payload, "scaled", "RMSE", path),
            "val_MAE_scaled": _metric(payload, "scaled", "MAE", path),
            "best_epoch": best_epoch,
        }

    missing = [seed for seed in SEEDS if seed not in runs]
    if missing:
        raise CheckError(f"missing variant validation seeds: {missing}")
    return runs


def load_original_rows(summary_path: Path) -> dict[int, dict[str, Any]]:
    """Return the original CNN-LSTM ``m=5`` rows for seeds 0-2.

    The summary may contain more seeds (the study runs five); only seeds 0, 1
    and 2 are selected, and each must appear exactly once.
    """
    if not summary_path.is_file():
        raise CheckError(f"original summary CSV does not exist: {summary_path}")

    try:
        with summary_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            fieldnames = set(reader.fieldnames or ())
            required = {
                "model",
                "m",
                "seed",
                "val_MAE_price",
                "val_RMSE_price",
                "val_MAE_scaled",
                "val_RMSE_scaled",
                "best_epoch",
            }
            missing_fields = sorted(required - fieldnames)
            if missing_fields:
                raise CheckError(
                    f"{summary_path}: missing column(s) {', '.join(missing_fields)}"
                )

            rows: dict[int, dict[str, Any]] = {}
            for line_number, row in enumerate(reader, start=2):
                if row.get("model") != ORIGINAL_MODEL:
                    continue
                try:
                    m_value = int(row["m"])
                    seed = int(row["seed"])
                except (KeyError, TypeError, ValueError) as exc:
                    raise CheckError(
                        f"{summary_path}:{line_number}: invalid m or seed"
                    ) from exc
                if m_value != M or seed not in SEEDS:
                    continue
                if seed in rows:
                    raise CheckError(
                        f"{summary_path}: duplicate {ORIGINAL_MODEL} m={M} "
                        f"row for seed {seed}"
                    )
                rows[seed] = _summary_row(row, summary_path, line_number, seed)
    except OSError as exc:
        raise CheckError(f"cannot read {summary_path}: {exc}") from exc

    missing = [seed for seed in SEEDS if seed not in rows]
    if missing:
        raise CheckError(
            f"{summary_path}: missing original {ORIGINAL_MODEL} m={M} "
            f"row(s) for seed(s) {missing}"
        )
    return rows


def _summary_row(
    row: dict[str, str], path: Path, line_number: int, seed: int
) -> dict[str, Any]:
    """Convert one summary CSV row into the fields the check uses."""
    values: dict[str, Any] = {"seed": seed}
    for column in (
        "val_RMSE_price",
        "val_MAE_price",
        "val_RMSE_scaled",
        "val_MAE_scaled",
    ):
        try:
            value = float(row[column])
        except (KeyError, TypeError, ValueError) as exc:
            raise CheckError(
                f"{path}:{line_number}: non-numeric {column} for seed {seed}"
            ) from exc
        if not math.isfinite(value):
            raise CheckError(
                f"{path}:{line_number}: non-finite {column} for seed {seed}"
            )
        values[column] = value
    try:
        values["best_epoch"] = int(row["best_epoch"])
    except (KeyError, TypeError, ValueError) as exc:
        raise CheckError(
            f"{path}:{line_number}: invalid best_epoch for seed {seed}"
        ) from exc
    return values


# ---------------------------------------------------------------------------
# Table, means and reporting
# ---------------------------------------------------------------------------


def build_summary_rows(
    original: dict[int, dict[str, Any]], variant: dict[int, dict[str, Any]]
) -> list[dict[str, Any]]:
    """Return one output row per original and variant run, ordered by seed."""
    rows: list[dict[str, Any]] = []
    for arm, runs in ((ORIGINAL_MODEL, original), (VARIANT_MODEL, variant)):
        for seed in SEEDS:
            run = runs[seed]
            rows.append(
                {
                    "arm": arm,
                    "seed": seed,
                    "val_RMSE_price": run["val_RMSE_price"],
                    "val_MAE_price": run["val_MAE_price"],
                    "val_RMSE_scaled": run["val_RMSE_scaled"],
                    "val_MAE_scaled": run["val_MAE_scaled"],
                    "best_epoch": run["best_epoch"],
                }
            )
    return rows


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write the per-run validation table, creating parent directories."""
    if len([row for row in rows if row["arm"] == ORIGINAL_MODEL]) != len(SEEDS):
        raise CheckError(f"expected {len(SEEDS)} original rows for {path}")
    if len([row for row in rows if row["arm"] == VARIANT_MODEL]) != len(SEEDS):
        raise CheckError(f"expected {len(SEEDS)} variant rows for {path}")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        writer.writerows(rows)


def arm_means(rows: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """Return the per-arm mean price-scale RMSE and MAE over the three seeds."""
    means: dict[str, dict[str, float]] = {}
    for arm in (ORIGINAL_MODEL, VARIANT_MODEL):
        arm_rows = [row for row in rows if row["arm"] == arm]
        if len(arm_rows) != len(SEEDS):
            raise CheckError(
                f"expected {len(SEEDS)} {arm} rows, found {len(arm_rows)}"
            )
        means[arm] = {
            "count": len(arm_rows),
            "val_RMSE_price": float(
                np.mean([row["val_RMSE_price"] for row in arm_rows])
            ),
            "val_MAE_price": float(
                np.mean([row["val_MAE_price"] for row in arm_rows])
            ),
        }
    return means


def seeds_with_lower_variant_rmse(
    original: dict[int, dict[str, Any]],
    variant: dict[int, dict[str, Any]],
) -> list[int]:
    """Return the seeds where the variant's price RMSE beats the original's."""
    return [
        seed
        for seed in SEEDS
        if variant[seed]["val_RMSE_price"] < original[seed]["val_RMSE_price"]
    ]


def print_report(
    means: dict[str, dict[str, float]],
    lower_seeds: list[int],
    out_path: Path,
) -> None:
    """Print the per-arm means and the per-seed win count."""
    print("arm,seeds,mean_val_RMSE_price,mean_val_MAE_price")
    for arm in (ORIGINAL_MODEL, VARIANT_MODEL):
        summary = means[arm]
        print(
            f"{arm},{summary['count']},"
            f"{summary['val_RMSE_price']:.6f},{summary['val_MAE_price']:.6f}"
        )
    seeds_text = ", ".join(str(seed) for seed in lower_seeds) or "none"
    print(
        f"{VARIANT_MODEL} lower val RMSE than {ORIGINAL_MODEL} on "
        f"{len(lower_seeds)}/{len(SEEDS)} seeds (seeds: {seeds_text})"
    )
    print(f"wrote {out_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check, write the table, and return the exit code."""
    args = build_parser().parse_args(argv)
    results_dir = Path(args.results_dir)
    bonus_dir = Path(args.bonus_dir) if args.bonus_dir else results_dir / "bonus"
    summary_path = (
        Path(args.summary) if args.summary else results_dir / "summary_val.csv"
    )
    out_path = Path(args.out) if args.out else bonus_dir / "summary_val.csv"

    try:
        # Test-set guard first: it must run before the bonus test stage and
        # before any selection table is written.
        check_test_guard(bonus_dir)
        variant_runs = load_variant_runs(bonus_dir)
        original_runs = load_original_rows(summary_path)
        rows = build_summary_rows(original_runs, variant_runs)
        means = arm_means(rows)
        lower_seeds = seeds_with_lower_variant_rmse(original_runs, variant_runs)
        write_summary(out_path, rows)
    except CheckError as exc:
        _fail(str(exc))
        return 1

    print_report(means, lower_seeds, out_path)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
