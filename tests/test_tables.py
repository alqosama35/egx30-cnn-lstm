"""Offline tests for the report tables (R28, R31).

Both generators are loaded directly from ``scripts/`` (no package import).
Every test builds synthetic data under ``tmp_path``; nothing reads the real
``results/`` tree, trains a model or touches the network.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

from src.config import Config
from src.data.loading import clean, load_raw

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str):
    """Load ``scripts/<name>.py`` without requiring ``scripts`` to be a package."""
    path = REPO_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"report_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Register before execution so dataclasses can resolve the module by name.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


split_counts = _load_script("split_counts")
test_table = _load_script("make_test_table")


# ---------------------------------------------------------------------------
# Split counts
# ---------------------------------------------------------------------------


def test_split_counts_tiny_series(make_csv, tmp_path):
    """A 40-row series gives the expected window counts for every split."""
    csv_path = make_csv(tmp_path / "raw.csv", n=40)
    clean_df = clean(load_raw(csv_path))

    # 40 raw rows -> 39 feature rows -> 39 - 5 + 1 = 35 windows. The split is
    # round(35 * 0.8) = 28 for train+validation, round(28 * 0.1) = 3 for
    # validation, leaving 25 train and 7 test windows.
    counts = split_counts.compute_split_counts(clean_df, 5, Config())

    assert counts["train"].windows == 25
    assert counts["val"].windows == 3
    assert counts["test"].windows == 7
    assert sum(count.windows for count in counts.values()) == 35

    # Raw rows covered include the history rows and the target row.
    assert counts["train"].rows_covered == 30
    assert counts["val"].rows_covered == 8
    assert counts["test"].rows_covered == 12

    for count in counts.values():
        assert count.first_target_date <= count.last_target_date


def test_split_counts_table_lists_every_m_and_split():
    """The Markdown table has one row per m and split."""
    def row(windows: int):
        return split_counts.SplitCount(
            windows=windows,
            first_target_date=split_counts.pd.Timestamp("2020-01-01"),
            last_target_date=split_counts.pd.Timestamp("2020-01-02"),
            rows_covered=windows + 4,
        )

    counts_by_m = {5: {key: row(1) for key in split_counts.SPLIT_KEYS}}
    counts_by_m[21] = {key: row(2) for key in split_counts.SPLIT_KEYS}

    table = split_counts.build_table(counts_by_m)
    body = [
        line
        for line in table.splitlines()
        if line.startswith("| ") and not line.startswith("| m |")
    ]

    assert len(body) == 2 * len(split_counts.SPLIT_KEYS)
    assert "| validation |" in table


def test_split_counts_mismatch_is_reported_not_forced():
    """A wrong expectation produces a message and never raises."""
    class Stub:
        windows = 1

    counts_by_m = {5: {"train": Stub(), "val": Stub(), "test": Stub()}}
    mismatches = split_counts.find_mismatches(
        counts_by_m, expected={"train": 2, "val": 1, "test": 1}
    )

    assert len(mismatches) == 1
    assert "train" in mismatches[0]


# ---------------------------------------------------------------------------
# Test table
# ---------------------------------------------------------------------------


def _write_test_final(path: Path, mae: float, mse: float, rmse: float) -> Path:
    """Write a minimal ``test_final.json`` with price and scaled metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "metrics": {
                    "price": {"MAE": mae, "MSE": mse, "RMSE": rmse},
                    "scaled": {
                        "MAE": mae / 10_000.0,
                        "MSE": mse / 10_000.0,
                        "RMSE": rmse / 10_000.0,
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    return path


def test_compute_stats_uses_sample_std():
    """Mean and ddof=1 standard deviation match the hand calculation."""
    mean, std = test_table.compute_stats([1.0, 2.0, 3.0, 4.0])

    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(math.sqrt(5.0 / 3.0))
    assert std != pytest.approx(1.118033988749895)  # population std (ddof=0)


def test_compute_stats_single_value_has_zero_spread():
    mean, std = test_table.compute_stats([42.0])

    assert mean == pytest.approx(42.0)
    assert std == 0.0


def test_describe_arm_labels_by_seed_count():
    """Labels carry the seed span and the sample size, not a fixed n."""
    assert test_table.describe_arm("Arm", [0, 1, 2]) == "Arm (seeds 0-2, n=3)"
    assert test_table.describe_arm("Arm", [0, 1, 2, 3, 4]) == "Arm (seeds 0-4, n=5)"
    assert test_table.describe_arm("Arm", [7]) == "Arm (seeds 7, n=1)"


def test_load_metrics_reads_both_scales(tmp_path):
    path = _write_test_final(tmp_path / "run" / "test_final.json", 10.0, 20.0, 30.0)

    assert test_table.load_metrics(path, "price") == {
        "MAE": 10.0,
        "MSE": 20.0,
        "RMSE": 30.0,
    }
    assert test_table.load_metrics(path, "scaled")["MAE"] == pytest.approx(0.001)


def test_render_table_mean_and_std_from_json(tmp_path):
    """The builder averages three synthetic seeds and keeps ddof=1 std."""
    runs = {}
    for seed, (mae, mse, rmse) in enumerate(
        [(1000.0, 10.0, 100.0), (2000.0, 20.0, 200.0), (3000.0, 30.0, 300.0)]
    ):
        runs[seed] = _write_test_final(
            tmp_path / f"arm_s{seed}" / "test_final.json", mae, mse, rmse
        )

    arm = test_table.collect_arm("Toy arm", runs, "price")
    table = test_table.render_table([arm], "price")

    # mean 2000, ddof=1 std 1000 for MAE/RMSE; mean 20, std 10 for MSE.
    assert "| Toy arm (seeds 0-2, n=3) |" in table
    assert "2,000.0 ± 1,000.0" in table
    assert "20.0 ± 10.0" in table
    assert "200.0 ± 100.0" in table


def test_build_arms_uses_existing_seed_folders_and_labels_counts(tmp_path):
    """Seeds are discovered from disk; each arm is labelled with its own n."""
    results = tmp_path / "results"
    bonus = results / "bonus"

    for seed in range(5):
        _write_test_final(
            results / f"cnn_lstm_m5_s{seed}" / "test_final.json", 1.0, 1.0, 1.0
        )
        _write_test_final(
            results / f"baseline_m5_s{seed}" / "test_final.json", 2.0, 2.0, 2.0
        )
    for seed in range(3):
        _write_test_final(
            bonus / f"cnn_lstm_delta_m5_s{seed}" / "test_final.json", 3.0, 3.0, 3.0
        )

    persistence = results / "persistence_test.json"
    persistence.write_text(
        json.dumps({"MAE": 0.5, "MSE": 2.0, "RMSE": 3.0}), encoding="utf-8"
    )

    arms = test_table.build_arms(results, bonus, persistence, "price")
    labels = [arm.display_label for arm in arms]

    assert len(arms) == 5
    assert labels[0] == "Persistence (tomorrow = today)"
    assert labels[1].endswith("(seeds 0-4, n=5)")
    assert "bonus comparison arm" in labels[2]
    assert labels[2].endswith("(seeds 0-2, n=3)")
    assert labels[3].endswith("(seeds 0-4, n=5)")
    assert labels[4].endswith("(seeds 0-2, n=3)")
    assert "| Persistence (tomorrow = today) | 0.5 | 2.0 | 3.0 |" in test_table.render_table(
        arms, "price"
    )

    # Persistence has no scaled metric, so Table B has only the model arms.
    scaled_arms = test_table.build_arms(results, bonus, persistence, "scaled")
    assert len(scaled_arms) == 4
    assert all("Persistence" not in arm.display_label for arm in scaled_arms)


def test_render_markdown_carries_scaled_warning():
    """Table B warns that scaled values are not comparable across scalings."""
    markdown = test_table.render_markdown([], [])

    assert "Table A: price scale (primary)" in markdown
    assert "Table B: scaled scale (secondary)" in markdown
    assert "NOT comparable across different scalings" in markdown
    assert "level-price" in markdown
    assert "loss.png" in markdown
