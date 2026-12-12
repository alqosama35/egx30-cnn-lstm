"""Offline tests for ``scripts/check_bonus_val.py`` (WP-D2).

Every test builds a synthetic ``results/`` tree under ``tmp_path``; nothing
reads the real artifacts, trains a model, touches the network or writes under
the repository's ``results/`` directory.
"""

from __future__ import annotations

import csv
import importlib.util
import json
import math
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_bonus_val.py"


def _load_check_module():
    """Load the check script without requiring ``scripts`` to be a package."""
    spec = importlib.util.spec_from_file_location("check_bonus_val", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


check = _load_check_module()

SUMMARY_FIELDS = (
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

# seed -> (val_RMSE_price, val_MAE_price, val_RMSE_scaled, val_MAE_scaled)
ORIGINAL_ROWS = {
    0: (100.0, 80.0, 0.010, 0.008),
    1: (200.0, 150.0, 0.020, 0.016),
    2: (300.0, 250.0, 0.030, 0.024),
    3: (400.0, 350.0, 0.040, 0.032),
    4: (500.0, 450.0, 0.050, 0.040),
}
VARIANT_ROWS = {
    0: (90.0, 70.0, 0.009, 0.007),
    1: (220.0, 180.0, 0.022, 0.018),
    2: (250.0, 210.0, 0.025, 0.021),
}


def _write_original_summary(
    path: Path, rows: dict[int, tuple[float, float, float, float]]
) -> None:
    """Write a runner-shaped ``summary_val.csv`` for the original model."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_FIELDS))
        writer.writeheader()
        for seed, (rmse, mae, rmse_scaled, mae_scaled) in rows.items():
            writer.writerow(
                {
                    "model": check.ORIGINAL_MODEL,
                    "m": check.M,
                    "seed": seed,
                    "val_MAE_price": mae,
                    "val_RMSE_price": rmse,
                    "val_MSE_price": rmse * rmse,
                    "val_MAE_scaled": mae_scaled,
                    "val_RMSE_scaled": rmse_scaled,
                    "val_MSE_scaled": rmse_scaled * rmse_scaled,
                    "best_epoch": 10 + seed,
                    "epochs_run": 20 + seed,
                }
            )


def _write_variant_run(
    bonus_dir: Path,
    seed: int,
    rmse: float,
    mae: float,
    rmse_scaled: float,
    mae_scaled: float,
    best_epoch: int = 7,
) -> Path:
    """Write one variant ``val_metrics.json`` in the runner's layout."""
    run_dir = bonus_dir / f"{check.VARIANT_MODEL}_m{check.M}_s{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "val_metrics.json"
    path.write_text(
        json.dumps(
            {
                "model": check.VARIANT_MODEL,
                "m": check.M,
                "seed": seed,
                "stage": "val",
                "metrics": {
                    "price": {"MAE": mae, "MSE": rmse * rmse, "RMSE": rmse},
                    "scaled": {
                        "MAE": mae_scaled,
                        "MSE": rmse_scaled * rmse_scaled,
                        "RMSE": rmse_scaled,
                    },
                },
                "best_epoch": best_epoch,
                "epochs_run": 20 + seed,
                "split_counts": {"train": 100, "val": 20},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _write_all_variant_runs(bonus_dir: Path) -> None:
    for seed, values in VARIANT_ROWS.items():
        _write_variant_run(bonus_dir, seed, *values)


def _paths(tmp_path: Path):
    """Return the CLI args and the interesting paths for a temp tree."""
    results_dir = tmp_path / "results"
    bonus_dir = results_dir / "bonus"
    summary_path = results_dir / "summary_val.csv"
    out_path = bonus_dir / "summary_val.csv"
    args = [
        "--results-dir",
        str(results_dir),
        "--bonus-dir",
        str(bonus_dir),
        "--summary",
        str(summary_path),
        "--out",
        str(out_path),
    ]
    return args, results_dir, bonus_dir, summary_path, out_path


def test_table_has_three_rows_per_arm_and_the_right_means(tmp_path, capsys):
    """A complete tree produces six rows and the printed per-arm means."""
    args, results_dir, bonus_dir, summary_path, out_path = _paths(tmp_path)
    _write_original_summary(summary_path, ORIGINAL_ROWS)
    _write_all_variant_runs(bonus_dir)

    exit_code = check.main(args)

    assert exit_code == 0
    with out_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == check.SUMMARY_FIELDS
        rows = list(reader)

    assert len(rows) == 2 * len(check.SEEDS)
    assert [row["arm"] for row in rows] == [
        check.ORIGINAL_MODEL,
    ] * 3 + [check.VARIANT_MODEL] * 3
    assert [int(row["seed"]) for row in rows] == [0, 1, 2, 0, 1, 2]

    original_rows = [row for row in rows if row["arm"] == check.ORIGINAL_MODEL]
    variant_rows = [row for row in rows if row["arm"] == check.VARIANT_MODEL]
    original_rmse = sum(float(row["val_RMSE_price"]) for row in original_rows) / 3
    original_mae = sum(float(row["val_MAE_price"]) for row in original_rows) / 3
    variant_rmse = sum(float(row["val_RMSE_price"]) for row in variant_rows) / 3
    variant_mae = sum(float(row["val_MAE_price"]) for row in variant_rows) / 3

    assert original_rmse == pytest.approx(200.0)
    assert original_mae == pytest.approx(160.0)
    assert variant_rmse == pytest.approx(560.0 / 3.0)
    assert variant_mae == pytest.approx(460.0 / 3.0)

    # The CSV keeps the per-run values, including the scaled scale and epoch.
    assert float(variant_rows[1]["val_RMSE_scaled"]) == pytest.approx(0.022)
    assert int(variant_rows[1]["best_epoch"]) == 7

    stdout = capsys.readouterr().out
    assert f"{check.ORIGINAL_MODEL},3" in stdout
    assert f"{check.VARIANT_MODEL},3" in stdout
    assert f"{original_rmse:.6f}" in stdout
    assert f"{variant_rmse:.6f}" in stdout
    assert f"{original_mae:.6f}" in stdout
    assert f"{variant_mae:.6f}" in stdout
    # Variant is lower on seeds 0 and 2, so 2 of 3.
    assert "2/3 seeds" in stdout
    assert "seeds: 0, 2" in stdout
    assert str(out_path) in stdout


def test_guard_fails_when_a_test_final_json_exists(tmp_path, capsys):
    """The test-set guard runs first, before any validation table is written."""
    args, results_dir, bonus_dir, summary_path, out_path = _paths(tmp_path)
    marker = bonus_dir / "cnn_lstm_delta_m5_s0" / "test_final.json"
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text("{}\n", encoding="utf-8")
    # Deliberately no validation runs and no summary: the guard must win.

    exit_code = check.main(args)

    assert exit_code != 0
    assert not out_path.exists()
    stderr = capsys.readouterr().err
    assert "test-set guard" in stderr
    assert "test_final.json" in stderr


def test_exit_code_is_nonzero_when_a_variant_seed_is_missing(tmp_path, capsys):
    """Only seeds 0 and 2 present: the check fails and writes no table."""
    args, results_dir, bonus_dir, summary_path, out_path = _paths(tmp_path)
    _write_original_summary(summary_path, ORIGINAL_ROWS)
    _write_variant_run(bonus_dir, 0, *VARIANT_ROWS[0])
    _write_variant_run(bonus_dir, 2, *VARIANT_ROWS[2])

    exit_code = check.main(args)

    assert exit_code != 0
    assert not out_path.exists()
    stderr = capsys.readouterr().err
    assert "exactly 3" in stderr
    assert "found 2" in stderr


def test_exit_code_is_nonzero_when_an_extra_variant_run_exists(tmp_path, capsys):
    """A fourth validation run means the selection set is not the fixed three."""
    args, results_dir, bonus_dir, summary_path, out_path = _paths(tmp_path)
    _write_original_summary(summary_path, ORIGINAL_ROWS)
    _write_all_variant_runs(bonus_dir)
    _write_variant_run(bonus_dir, 3, 400.0, 300.0, 0.04, 0.03)

    exit_code = check.main(args)

    assert exit_code != 0
    assert not out_path.exists()
    assert "found 4" in capsys.readouterr().err


def test_exit_code_is_nonzero_when_an_original_seed_is_missing(tmp_path, capsys):
    """The original arm must also supply seeds 0, 1 and 2."""
    args, results_dir, bonus_dir, summary_path, out_path = _paths(tmp_path)
    _write_original_summary(
        summary_path, {seed: ORIGINAL_ROWS[seed] for seed in (0, 1)}
    )
    _write_all_variant_runs(bonus_dir)

    exit_code = check.main(args)

    assert exit_code != 0
    assert not out_path.exists()
    stderr = capsys.readouterr().err
    assert "missing original" in stderr
    assert "seed(s) [2]" in stderr


def test_val_persistence_rmse_uses_validation_prices_only():
    """The helper scores tomorrow=today on the validation close series."""
    prices = [100.0, 110.0, 100.0]
    expected = math.sqrt((10.0**2 + (-10.0) ** 2) / 2.0)

    assert check.val_persistence_rmse(prices) == pytest.approx(expected)

    with pytest.raises(ValueError):
        check.val_persistence_rmse([100.0])
    with pytest.raises(ValueError):
        check.val_persistence_rmse([100.0, float("nan"), 102.0])
