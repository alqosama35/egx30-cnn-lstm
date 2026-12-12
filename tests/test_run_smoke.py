"""Smoke tests for the WP11 experiment runner (synthetic data only)."""

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

import csv
import inspect
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config, default_config
from src.data.features import build_features
from src.data.loading import clean, load_raw
from src.run_experiment import (
    _evaluate_validation,
    _prepare_train_val_data,
    main,
)


def _paths(node):
    """Yield every mapping key found recursively in a JSON-like value."""
    if isinstance(node, dict):
        for key, value in node.items():
            yield key
            yield from _paths(value)
    elif isinstance(node, list):
        for value in node:
            yield from _paths(value)


def _mentions_test(node) -> bool:
    """Return whether any nested mapping key contains the word 'test'."""
    return any("test" in str(key).lower() for key in _paths(node))


def _run_args(model: str, stage: str, csv: Path, out_dir: Path, *extra: str) -> list[str]:
    return [
        "--model",
        model,
        "--m",
        "5",
        "--seed",
        "0",
        "--stage",
        stage,
        "--epochs",
        "2",
        "--csv",
        str(csv),
        "--out-dir",
        str(out_dir),
        *extra,
    ]


@pytest.mark.parametrize("model", ["cnn_lstm", "baseline"])
def test_val_stage_writes_artifacts_and_no_test_output(model, make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")
    out_dir = tmp_path / "results"

    assert main(_run_args(model, "val", csv_path, out_dir)) == 0

    run_dir = out_dir / f"{model}_m5_s0"
    for name in (
        "history.json",
        "scaler.json",
        "loss.png",
        "run_info.json",
        "val_metrics.json",
    ):
        artifact = run_dir / name
        assert artifact.exists(), name
        assert artifact.stat().st_size > 0, name
    assert (out_dir / "summary_val.csv").exists()

    # The validation stage must not leak test information into its metrics.
    with (run_dir / "val_metrics.json").open(encoding="utf-8") as handle:
        val_metrics = json.load(handle)
    assert not _mentions_test(val_metrics)

    # The val stage never creates a final-test marker.
    assert not (run_dir / "test_final.json").exists()
    assert not (out_dir / "test_final.json").exists()

    # run_info carries the identity and provenance of the run.
    with (run_dir / "run_info.json").open(encoding="utf-8") as handle:
        run_info = json.load(handle)
    assert run_info["model"] == model
    assert run_info["m"] == 5
    assert run_info["seed"] == 0
    assert isinstance(run_info["git_commit"], str)
    assert run_info["git_commit"].strip()
    assert run_info["split_counts"]["train"] > 0
    assert run_info["split_counts"]["val"] > 0


def test_test_stage_requires_confirm_final(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")
    out_dir = tmp_path / "results"

    assert main(_run_args("cnn_lstm", "test", csv_path, out_dir)) == 2

    markers = list(out_dir.rglob("test_final.json")) if out_dir.exists() else []
    assert markers == []


def test_test_stage_is_single_use(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")
    out_dir = tmp_path / "results"
    args = _run_args("cnn_lstm", "test", csv_path, out_dir, "--confirm-final")

    assert main(args) == 0

    marker = out_dir / "cnn_lstm_m5_s0" / "test_final.json"
    assert marker.exists()
    with marker.open(encoding="utf-8") as handle:
        test_record = json.load(handle)
    assert test_record["scaler_scope"] == "train"
    assert (out_dir / "persistence_test.json").exists()
    before = marker.read_bytes()

    # A second identical call is refused and leaves the marker untouched.
    assert main(args) == 3
    assert marker.read_bytes() == before


@pytest.mark.parametrize("helper", [_evaluate_validation, _prepare_train_val_data])
def test_val_helpers_have_no_test_arguments(helper):
    parameters = inspect.signature(helper).parameters
    assert not any("test" in name.lower() for name in parameters)


def _inflate_test_period_row(csv_path: Path) -> Path:
    """Set extreme values on the second-newest raw row (the last feature row).

    ``build_features`` drops the newest row, so row index 1 of the newest-first
    export is the final feature row and falls inside the chronological test
    split. Its values therefore exceed every training value and make the
    ``train`` and ``all`` scaling scopes observably different.
    """
    raw = pd.read_csv(
        csv_path, encoding="utf-8-sig", dtype=str, keep_default_na=False
    )
    row = raw.index[1]
    raw.loc[row, "Open"] = "50,000.00"
    raw.loc[row, "High"] = "50,500.00"
    raw.loc[row, "Low"] = "49,500.00"
    raw.loc[row, "Vol."] = "999.00M"
    raw.loc[row, "Change %"] = "99.00%"
    raw.to_csv(
        csv_path, index=False, encoding="utf-8-sig", quoting=csv.QUOTE_ALL
    )
    return csv_path


def test_default_scaler_scope_is_train(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")
    out_dir = tmp_path / "results"

    assert main(_run_args("cnn_lstm", "val", csv_path, out_dir)) == 0

    with (out_dir / "cnn_lstm_m5_s0" / "run_info.json").open(
        encoding="utf-8"
    ) as handle:
        run_info = json.load(handle)
    assert run_info["scaler_scope"] == "train"


def test_scaler_scope_all_fits_on_whole_series(make_csv, tmp_path):
    csv_path = _inflate_test_period_row(make_csv(tmp_path / "synthetic.csv"))
    train_out = tmp_path / "train_scope"
    all_out = tmp_path / "all_scope"

    assert main(_run_args("cnn_lstm", "val", csv_path, train_out)) == 0
    assert (
        main(
            _run_args(
                "cnn_lstm", "val", csv_path, all_out, "--scaler-scope", "all"
            )
        )
        == 0
    )

    all_run = all_out / "cnn_lstm_m5_s0"
    with (all_run / "run_info.json").open(encoding="utf-8") as handle:
        assert json.load(handle)["scaler_scope"] == "all"

    clean_df = clean(load_raw(csv_path))
    features, target, _ = build_features(clean_df, default_config().features)

    with (all_run / "scaler.json").open(encoding="utf-8") as handle:
        all_scaler = json.load(handle)
    np.testing.assert_allclose(
        all_scaler["feature_min"], features.min(axis=0), rtol=0, atol=0
    )
    np.testing.assert_allclose(
        all_scaler["feature_max"], features.max(axis=0), rtol=0, atol=0
    )
    assert all_scaler["target_min"] == pytest.approx(float(target.min()))
    assert all_scaler["target_max"] == pytest.approx(float(target.max()))

    # The inflated test-period row makes the two scopes differ: "train" never
    # sees the 50,000 open, while "all" fits it.
    with (train_out / "cnn_lstm_m5_s0" / "scaler.json").open(
        encoding="utf-8"
    ) as handle:
        train_scaler = json.load(handle)
    open_index = default_config().features.index("Open")
    assert all_scaler["feature_max"][open_index] == pytest.approx(50_000.0)
    assert (
        all_scaler["feature_max"][open_index]
        > train_scaler["feature_max"][open_index]
    )


def test_invalid_scaler_scope_is_rejected(make_csv, tmp_path):
    csv_path = make_csv(tmp_path / "synthetic.csv")

    with pytest.raises(SystemExit) as excinfo:
        main(
            _run_args(
                "cnn_lstm",
                "val",
                csv_path,
                tmp_path / "results",
                "--scaler-scope",
                "bogus",
            )
        )
    assert excinfo.value.code == 2


def test_tiny_config_fixture(tiny_config):
    assert isinstance(tiny_config, Config)
    assert tiny_config.max_epochs == 2
    assert tiny_config.patience == 1
    assert tiny_config.batch_size == 16
    assert tiny_config.seeds == (0,)
    assert tiny_config.window_candidates == (5,)
