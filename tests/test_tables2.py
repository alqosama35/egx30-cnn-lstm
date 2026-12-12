"""Offline tests for the regenerated result tables (corrected protocol).

The generators are loaded directly from ``scripts/``.  Every test builds
synthetic JSON/CSV under ``tmp_path``; nothing reads the real ``results/``
tree, trains a model, evaluates a test set or touches the network.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    """Load ``scripts/<name>.py`` without requiring ``scripts`` to be a package."""
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tables2_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


test_table = _load_script("make_test_table")
validation_table = _load_script("make_validation_table")
repro_table = _load_script("make_repro_table")
egx_ablation = _load_script("make_egx_ablation")


def _write_test_final(
    path: Path,
    *,
    mae: float,
    mse: float,
    rmse: float,
    scaled_mae: float | None = None,
    scaled_mse: float | None = None,
    scaled_rmse: float | None = None,
    model: str | None = None,
    m: int | None = None,
    seed: int | None = None,
    scaler_scope: str | None = None,
) -> Path:
    """Write a minimal ``test_final.json`` with price and scaled metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, object] = {
        "metrics": {
            "price": {"MAE": mae, "MSE": mse, "RMSE": rmse},
            "scaled": {
                "MAE": mae / 10_000.0 if scaled_mae is None else scaled_mae,
                "MSE": mse / 10_000.0 if scaled_mse is None else scaled_mse,
                "RMSE": rmse / 10_000.0 if scaled_rmse is None else scaled_rmse,
            },
        }
    }
    if model is not None:
        payload["model"] = model
    if m is not None:
        payload["m"] = m
    if seed is not None:
        payload["seed"] = seed
    if scaler_scope is not None:
        payload["scaler_scope"] = scaler_scope
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _write_summary_csv(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write a validation summary CSV with the columns the script needs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = "model,m,seed,val_MAE_price,val_RMSE_price\n"
    body = "".join(
        f"{row['model']},{row['m']},{row['seed']},"
        f"{row['val_MAE_price']},{row['val_RMSE_price']}\n"
        for row in rows
    )
    path.write_text(header + body, encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Test table: corrected m = 21 protocol and the m = 5 legacy row
# ---------------------------------------------------------------------------


def test_test_table_protocol_uses_m21_and_drops_missing_m5(tmp_path):
    """The protocol rows are m = 21; no m = 5 row exists without test files."""
    results = tmp_path / "results"
    bonus = results / "bonus"
    for seed in range(5):
        _write_test_final(
            results / f"cnn_lstm_m21_s{seed}" / "test_final.json",
            mae=10.0 + seed,
            mse=100.0 + seed,
            rmse=20.0 + seed,
        )
        _write_test_final(
            results / f"baseline_m21_s{seed}" / "test_final.json",
            mae=30.0 + seed,
            mse=900.0 + seed,
            rmse=40.0 + seed,
        )
    for seed in range(3):
        _write_test_final(
            bonus / f"cnn_lstm_delta_m5_s{seed}" / "test_final.json",
            mae=1.0,
            mse=2.0,
            rmse=3.0,
        )
    persistence = results / "persistence_test.json"
    persistence.write_text(
        json.dumps({"MAE": 0.5, "MSE": 2.0, "RMSE": 3.0}), encoding="utf-8"
    )

    arms = test_table.build_arms(results, bonus, persistence, "price")
    labels = [arm.display_label for arm in arms]

    assert len(arms) == 4
    assert labels[0] == "Persistence (tomorrow = today)"
    assert "m = 21" in labels[1] and labels[1].endswith("(seeds 0-4, n=5)")
    assert "m = 21" in labels[2] and labels[2].endswith("(seeds 0-4, n=5)")
    assert labels[3].endswith("(seeds 0-2, n=3)")
    assert not any("original seeds 0-2 comparison" in label for label in labels)


def test_test_table_keeps_m5_comparison_when_runs_exist(tmp_path):
    """When m = 5 test files exist, the superseded comparison row is labelled."""
    results = tmp_path / "results"
    bonus = results / "bonus"
    for seed in range(5):
        _write_test_final(
            results / f"cnn_lstm_m21_s{seed}" / "test_final.json",
            mae=10.0,
            mse=100.0,
            rmse=20.0,
        )
        _write_test_final(
            results / f"baseline_m21_s{seed}" / "test_final.json",
            mae=30.0,
            mse=900.0,
            rmse=40.0,
        )
    for seed in range(3):
        _write_test_final(
            results / f"cnn_lstm_m5_s{seed}" / "test_final.json",
            mae=5.0,
            mse=50.0,
            rmse=7.0,
        )
        _write_test_final(
            bonus / f"cnn_lstm_delta_m5_s{seed}" / "test_final.json",
            mae=1.0,
            mse=2.0,
            rmse=3.0,
        )
    persistence = results / "persistence_test.json"
    persistence.write_text(
        json.dumps({"MAE": 0.5, "MSE": 2.0, "RMSE": 3.0}), encoding="utf-8"
    )

    arms = test_table.build_arms(results, bonus, persistence, "price")
    labels = [arm.display_label for arm in arms]

    assert len(arms) == 5
    assert "m = 5" in labels[2]
    assert "original seeds 0-2 comparison" in labels[2]
    assert "superseded" in labels[2]
    assert labels[2].endswith("(seeds 0-2, n=3)")


def test_test_table_legacy_layout_labels_m5_as_bonus_comparison(tmp_path):
    """An m = 5-only tree still works and labels the reuse as the bonus arm."""
    results = tmp_path / "results"
    bonus = results / "bonus"
    for seed in range(5):
        _write_test_final(
            results / f"cnn_lstm_m5_s{seed}" / "test_final.json",
            mae=5.0,
            mse=50.0,
            rmse=7.0,
        )
        _write_test_final(
            results / f"baseline_m5_s{seed}" / "test_final.json",
            mae=6.0,
            mse=60.0,
            rmse=8.0,
        )
    for seed in range(3):
        _write_test_final(
            bonus / f"cnn_lstm_delta_m5_s{seed}" / "test_final.json",
            mae=1.0,
            mse=2.0,
            rmse=3.0,
        )
    persistence = results / "persistence_test.json"
    persistence.write_text(
        json.dumps({"MAE": 0.5, "MSE": 2.0, "RMSE": 3.0}), encoding="utf-8"
    )

    arms = test_table.build_arms(results, bonus, persistence, "price")
    labels = [arm.display_label for arm in arms]

    assert len(arms) == 5
    assert "bonus comparison arm" in labels[2]
    assert "superseded" in labels[2]


# ---------------------------------------------------------------------------
# Validation grid: mean/std and chosen window
# ---------------------------------------------------------------------------


def test_compute_stats_uses_sample_std():
    stat = validation_table.compute_stats([1.0, 2.0, 3.0, 4.0])

    assert stat.n == 4
    assert stat.mean == pytest.approx(2.5)
    assert stat.std == pytest.approx(math.sqrt(5.0 / 3.0))


def test_validation_grid_summarises_and_chooses_lowest_rmse(tmp_path):
    summary_path = _write_summary_csv(
        tmp_path / "summary_val.csv",
        [
            {"model": "cnn_lstm", "m": 5, "seed": 0, "val_MAE_price": 10.0, "val_RMSE_price": 100.0},
            {"model": "cnn_lstm", "m": 5, "seed": 1, "val_MAE_price": 12.0, "val_RMSE_price": 300.0},
            {"model": "cnn_lstm", "m": 21, "seed": 0, "val_MAE_price": 5.0, "val_RMSE_price": 50.0},
            {"model": "cnn_lstm", "m": 21, "seed": 1, "val_MAE_price": 7.0, "val_RMSE_price": 150.0},
            {"model": "baseline", "m": 5, "seed": 0, "val_MAE_price": 20.0, "val_RMSE_price": 200.0},
            {"model": "baseline", "m": 21, "seed": 0, "val_MAE_price": 22.0, "val_RMSE_price": 220.0},
        ],
    )
    bonus_path = _write_summary_csv(
        tmp_path / "bonus" / "summary_val.csv",
        [
            {"model": "cnn_lstm_delta", "m": 5, "seed": 0, "val_MAE_price": 1.0, "val_RMSE_price": 2.0},
            {"model": "cnn_lstm_delta", "m": 5, "seed": 1, "val_MAE_price": 3.0, "val_RMSE_price": 4.0},
        ],
    )

    summary = validation_table.summarise(validation_table.read_grid(summary_path))
    bonus = validation_table.summarise(validation_table.read_grid(bonus_path))

    cnn5 = summary[("cnn_lstm", 5)][validation_table.RMSE_COLUMN]
    cnn21 = summary[("cnn_lstm", 21)][validation_table.RMSE_COLUMN]
    assert cnn5.n == 2
    assert cnn5.mean == pytest.approx(200.0)
    assert cnn5.std == pytest.approx(math.sqrt(20_000.0))
    assert cnn21.mean == pytest.approx(100.0)
    assert validation_table.choose_window(summary) == 21
    assert bonus[("cnn_lstm_delta", 5)][validation_table.RMSE_COLUMN].std == pytest.approx(math.sqrt(2.0))

    markdown = validation_table.render_markdown(summary, bonus)
    assert "m = 21" in markdown
    assert "Bonus variant validation" in markdown
    assert "| cnn_lstm | 21 | 2 |" in markdown


# ---------------------------------------------------------------------------
# Paper reproduction: mean, ratio counts, median and geometric mean
# ---------------------------------------------------------------------------


def test_repro_build_cells_averages_corrected_seeds(tmp_path):
    paper_root = tmp_path / "paper"
    for seed, mse in enumerate([0.001, 0.002, 0.003]):
        _write_test_final(
            paper_root / "dax_long" / f"cnn_lstm_m5_s{seed}" / "test_final.json",
            mae=0.01,
            mse=1.0,
            rmse=1.0,
            scaled_mse=mse,
            scaled_mae=0.01 * (seed + 1),
            m=5,
            seed=seed,
            scaler_scope="all",
        )

    cells = repro_table.build_cells(
        paper_root, datasets=[("dax_long", "DAX 2014-19")], windows=[5]
    )

    assert len(cells) == 1
    cell = cells[0]
    assert cell["paper_mse"] == pytest.approx(0.0079)
    assert cell["our_mse"].n == 3
    assert cell["our_mse"].mean == pytest.approx(0.002)
    assert cell["our_mse"].std == pytest.approx(0.001)
    assert cell["our_mae"].mean == pytest.approx(0.02)


def test_repro_ratio_summary_counts_and_central_tendency():
    def cell(paper: float, ours: float):
        return {
            "paper_mse": paper,
            "paper_mae": paper,
            "our_mse": repro_table.Stat(n=3, mean=ours, std=0.0),
            "our_mae": repro_table.Stat(n=3, mean=ours, std=0.0),
        }

    cells = [cell(1.0, 0.5), cell(1.0, 2.0), cell(1.0, 1.0)]
    summary = repro_table.ratio_summary(cells, "mse")

    assert summary.lower == 1
    assert summary.total == 3
    assert summary.median == pytest.approx(1.0)
    assert summary.geometric_mean == pytest.approx(1.0)

    # Equal cells are not counted as lower.
    equal = repro_table.ratio_summary([cell(1.0, 1.0)], "mse")
    assert equal.lower == 0
    assert equal.total == 1


def test_repro_render_reports_counts_from_cells():
    cells = [
        {
            "key": "dax_long",
            "dataset": "DAX 2014-19",
            "m": 5,
            "paper_mse": 1.0,
            "paper_mae": 1.0,
            "our_mse": repro_table.Stat(n=3, mean=0.5, std=0.1),
            "our_mae": repro_table.Stat(n=3, mean=0.25, std=0.05),
        }
    ]
    markdown = repro_table.render_markdown(cells)

    assert "ours lower in **1 of 1** cells" in markdown
    assert "median **0.50**" in markdown
    assert "geometric mean **0.50**" in markdown
    assert "runs: 3" in markdown


# ---------------------------------------------------------------------------
# EGX ablation: present/missing windows and n
# ---------------------------------------------------------------------------


def test_egx_ablation_reports_missing_protocol_windows(tmp_path):
    results = tmp_path / "results"
    scope = results / "egx_scope_all"

    for seed in range(2):
        _write_test_final(
            results / f"cnn_lstm_m21_s{seed}" / "test_final.json",
            mae=100.0 + 200.0 * seed,
            mse=1.0,
            rmse=110.0 + 220.0 * seed,
            scaler_scope="train",
        )
    _write_test_final(
        scope / "cnn_lstm_m5_s0" / "test_final.json",
        mae=500.0,
        mse=1.0,
        rmse=600.0,
        scaler_scope="all",
    )
    for seed in range(3):
        _write_test_final(
            scope / f"cnn_lstm_m21_s{seed}" / "test_final.json",
            mae=400.0,
            mse=1.0,
            rmse=450.0,
            scaler_scope="all",
        )

    rows = egx_ablation.build_rows(results)
    protocol21 = next(
        row
        for row in rows
        if row.scaling == egx_ablation.PROTOCOL_LABEL and row.m == 21
    )
    protocol5 = next(
        row
        for row in rows
        if row.scaling == egx_ablation.PROTOCOL_LABEL and row.m == 5
    )
    scope5 = next(
        row
        for row in rows
        if row.scaling == egx_ablation.SCOPE_ALL_LABEL and row.m == 5
    )
    scope42 = next(
        row
        for row in rows
        if row.scaling == egx_ablation.SCOPE_ALL_LABEL and row.m == 42
    )

    assert protocol21.available
    assert protocol21.mae.n == 2
    assert protocol21.mae.mean == pytest.approx(200.0)
    assert protocol21.mae.std == pytest.approx(math.sqrt(20_000.0))
    assert protocol21.scope == "train"
    assert not protocol5.available and protocol5.note.startswith("missing")
    assert scope5.available and scope5.mae.n == 1 and scope5.mae.std == 0.0
    assert not scope42.available

    markdown = egx_ablation.render_markdown(rows)
    assert "Train-only scaling (protocol)" in markdown
    assert "Whole-series scaling (scope all)" in markdown
    assert "missing (no test_final.json)" not in markdown  # only the table uses --
    assert "they are missing for m = 5, m = 42" in markdown
