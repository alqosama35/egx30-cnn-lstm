"""Offline tests for the WP-B report model material.

The generator is loaded directly from ``scripts/`` (no package import), every
artifact is written under ``tmp_path``, and nothing touches the network, trains
a model or writes into ``results/``.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from src.config import default_config

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "make_report_model.py"
PNG_MAGIC = b"\x89PNG"


def _load_script_module():
    """Load ``scripts/make_report_model.py`` without requiring a package."""
    spec = importlib.util.spec_from_file_location("make_report_model", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


report_script = _load_script_module()


def test_script_runs_into_tmp_path(tmp_path):
    """The generator writes the Markdown and PNG only where it is told."""
    pytest.importorskip("tensorflow")

    md_path = tmp_path / "REPORT_MODEL.md"
    png_path = tmp_path / "figures" / "cnn_lstm_block.png"

    exit_code = report_script.main(
        ["--out-md", str(md_path), "--out-png", str(png_path)]
    )

    assert exit_code == 0
    assert md_path.is_file()
    assert png_path.is_file()
    assert png_path.read_bytes().startswith(PNG_MAGIC)
    assert md_path.parent == tmp_path
    assert png_path.parent == tmp_path / "figures"
    assert not (tmp_path / "results").exists()


def test_every_row_has_its_paper_and_ours_value_in_the_table():
    """The rendered hyperparameter table contains both sides of every row."""
    cfg = default_config()
    rows = report_script.build_hyperparameter_rows(cfg)
    table = report_script.render_hyperparameter_table(rows)

    assert rows, "the paper-versus-ours table must not be empty"
    for row in rows:
        assert row["paper"], f"missing paper value for {row['parameter']}"
        assert row["ours"], f"missing ours value for {row['parameter']}"
        assert row["same"] in {"Yes", "No"}
        assert row["paper"] in table
        assert row["ours"] in table

        field = row.get("config_field")
        if field is not None:
            # Scalar config values must be exactly what default_config() says.
            assert str(getattr(cfg, field)) in row["ours"]


def test_parameter_count_from_model_equals_sum_in_printed_table():
    """The printed layer rows add up to the model's own parameter count."""
    pytest.importorskip("tensorflow")
    from src.models.cnn_lstm import build_cnn_lstm

    cfg = default_config()
    rows = report_script.build_layer_rows(cfg, m=5, n_features=6)
    model = build_cnn_lstm(5, 6, cfg)

    assert [row["layer"] for row in rows] == [
        "Input",
        "Conv1D",
        "LSTM",
        "BatchNormalization",
        "Dropout",
        "Dense",
    ]
    assert [row["output_shape"] for row in rows] == [
        "(None, 5, 6)",
        "(None, 5, 32)",
        "(None, 128)",
        "(None, 128)",
        "(None, 128)",
        "(None, 1)",
    ]
    assert report_script.parameter_total(rows) == model.count_params()

    table = report_script.render_layer_table(rows, cfg=cfg)
    layer_lines = [
        line
        for line in table.splitlines()
        if line.startswith("| ")
        and not line.startswith("| Layer")
        and not line.startswith("|---")
        and not line.startswith("| **Total**")
    ]
    assert len(layer_lines) == len(rows)

    printed_params = []
    for line in layer_lines:
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        printed_params.append(int(cells[2].replace(",", "")))
    assert sum(printed_params) == model.count_params()

    total_line = next(
        line for line in table.splitlines() if line.startswith("| **Total**")
    )
    assert f"**{model.count_params():,}**" in total_line


def test_second_run_rewrites_the_same_table(tmp_path):
    """Running the generator twice is idempotent (no timestamps or drift)."""
    pytest.importorskip("tensorflow")

    md_path = tmp_path / "REPORT_MODEL.md"
    png_path = tmp_path / "block.png"

    report_script.main(["--out-md", str(md_path), "--out-png", str(png_path)])
    first = md_path.read_text(encoding="utf-8")

    report_script.main(["--out-md", str(md_path), "--out-png", str(png_path)])
    second = md_path.read_text(encoding="utf-8")

    assert second == first
    assert "| **Total** |" in second
