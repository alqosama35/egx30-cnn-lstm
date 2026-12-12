"""Regenerate the WP-B report model material.

The script is the single source for:

* ``docs/REPORT_MODEL.md`` -- the layer/shape/parameter table, the paper-versus-
  ours hyperparameter table and the Mermaid block diagram.
* ``docs/figures/cnn_lstm_block.png`` -- the same block diagram rendered with
  matplotlib boxes and arrows (so it can be embedded in Word/PDF).

All "ours" values come from :func:`src.config.default_config`, and all layer
sizes and parameter counts come from
:func:`src.models.cnn_lstm.build_cnn_lstm` with ``m=5`` and ``n_features=6``.
The script never trains a model, never reads the dataset and never writes
under ``results/``.

Usage::

    .venv/bin/python scripts/make_report_model.py
    .venv/bin/python scripts/make_report_model.py --out-md /tmp/report.md \
        --out-png /tmp/block.png
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any, Sequence

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - only for direct CLI use
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import Config, default_config  # noqa: E402

DEFAULT_M = 5
DEFAULT_N_FEATURES = 6
DEFAULT_DPI = 150

#: Paper sources used in the table. The architecture rows come from Table 1
#: and Sec. 3.1.1; the training rows come from Sec. 3.2.4.
PAPER_ARCH = "Table 1; Sec. 3.1.1"
PAPER_TRAINING = "Sec. 3.2.4"


def _shape_text(shape: Sequence[Any]) -> str:
    """Format a Keras shape tuple with ``None`` for the batch dimension."""
    return "(" + ", ".join("None" if dim is None else str(dim) for dim in shape) + ")"


def _count_formula(
    layer: str, cfg: Config, n_features: int, params: int
) -> str:
    """Return the closed-form parameter count for one layer."""
    if layer == "Input":
        return "no weights"
    if layer == "Conv1D":
        return (
            f"{n_features} × {cfg.conv_kernel} × {cfg.conv_filters} + "
            f"{cfg.conv_filters} = {params:,}"
        )
    if layer == "LSTM":
        return (
            f"4 × {cfg.lstm_units} × ({cfg.conv_filters} + "
            f"{cfg.lstm_units} + 1) = {params:,}"
        )
    if layer == "BatchNormalization":
        return (
            f"4 × {cfg.lstm_units} = {params:,} "
            "(gamma, beta, moving mean, moving variance)"
        )
    if layer == "Dropout":
        return "no weights"
    if layer == "Dense":
        return f"{params - 1} × 1 + 1 = {params:,}"
    return ""


def build_layer_rows(
    cfg: Config | None = None, m: int = DEFAULT_M, n_features: int = DEFAULT_N_FEATURES
) -> list[dict[str, Any]]:
    """Build the layer table rows from the actual Keras model.

    The Input row is added by hand because Keras 3 does not list an explicit
    ``InputLayer`` in ``model.layers``. Parameter counts are read from the
    built layers, so they cannot drift from the model.
    """
    if cfg is None:
        cfg = default_config()

    # Imported lazily so the rest of the module (and the hyperparameter table)
    # does not require TensorFlow.
    from src.models.cnn_lstm import build_cnn_lstm

    model = build_cnn_lstm(m, n_features, cfg)
    rows: list[dict[str, Any]] = [
        {
            "layer": "Input",
            "output_shape": _shape_text((None, m, n_features)),
            "params": 0,
            "trainable": 0,
            "non_trainable": 0,
            "formula": _count_formula("Input", cfg, n_features, 0),
        }
    ]

    for layer in model.layers:
        name = type(layer).__name__
        params = int(layer.count_params())
        trainable = int(
            sum(math.prod(weight.shape) for weight in layer.trainable_weights)
        )
        non_trainable = int(
            sum(math.prod(weight.shape) for weight in layer.non_trainable_weights)
        )
        if params != trainable + non_trainable:
            raise RuntimeError(
                f"parameter split for {name} does not add up: "
                f"{params} != {trainable} + {non_trainable}"
            )
        rows.append(
            {
                "layer": name,
                "output_shape": _shape_text(layer.output.shape),
                "params": params,
                "trainable": trainable,
                "non_trainable": non_trainable,
                "formula": _count_formula(name, cfg, n_features, params),
            }
        )

    total = parameter_total(rows)
    if total != int(model.count_params()):
        raise RuntimeError(
            f"sum of layer parameters ({total}) does not match "
            f"model.count_params() ({model.count_params()})"
        )
    return rows


def parameter_total(rows: Sequence[dict[str, Any]]) -> int:
    """Return the sum of the per-layer parameter counts."""
    return sum(int(row["params"]) for row in rows)


def build_hyperparameter_rows(cfg: Config | None = None) -> list[dict[str, Any]]:
    """Build the paper-versus-ours table rows.

    The "ours" values are read from ``cfg`` or from the model/training code.
    Reasons only cite deviations already recorded in ``docs/DEVIATIONS.md``,
    ``docs/dataset_report.md`` and ``docs/RESULTS.md``.
    """
    if cfg is None:
        cfg = default_config()

    def row(
        parameter: str,
        paper: str,
        paper_source: str,
        ours: str,
        ours_source: str,
        same: str,
        reason: str = "—",
        config_field: str | None = None,
    ) -> dict[str, Any]:
        return {
            "parameter": parameter,
            "paper": paper,
            "paper_source": paper_source,
            "ours": ours,
            "ours_source": ours_source,
            "same": same,
            "reason": reason,
            "config_field": config_field,
        }

    train_share = cfg.train_frac * (1.0 - cfg.val_frac_of_train)
    val_share = cfg.train_frac * cfg.val_frac_of_train
    test_share = 1.0 - cfg.train_frac

    return [
        row(
            "Dataset",
            "Paper's own indices: DAX, DOW and S&P 500",
            "Sec. 3.2.1",
            "EGX 30 daily, 3,001 rows, 2014-01-02 to 2026-05-05",
            "docs/dataset_report.md",
            "No",
            "D-02: different market, period and size, so absolute errors are "
            "not comparable; only relative ordering is comparable "
            "(docs/dataset_report.md, docs/RESULTS.md).",
        ),
        row(
            "Input features",
            "Six: Open, High, Low, Medium=(High+Low)/2, Volume, Change (OHLMVC)",
            "Sec. 3.2.2",
            ", ".join(cfg.features),
            "config.features",
            "Yes",
            "D-01: the same six paper features are used; close is the target, "
            "not an input.",
        ),
        row(
            "Target",
            "Next-day close (one-step); close is not an input",
            "Sec. 3.2.2",
            f"{cfg.target} (= close; B6 check passed)",
            "config.target; docs/dataset_report.md",
            "Yes",
            "D-04: 'Price' is the close; dataset_report.md verifies Change % "
            "matches it, so this is not a deviation.",
        ),
        row(
            "Look-back window m",
            "{5, 21, 42} days",
            "Sec. 3.2.2",
            f"{cfg.window_candidates} (m=21 selected on validation)",
            "config.window_candidates; docs/RESULTS.md",
            "Yes",
            "Same candidate set; m=21 was selected on validation only and is "
            "the protocol window, while m=5 is the pre-registered bonus window "
            "(docs/RESULTS.md).",
        ),
        row(
            "Layer order",
            "Input -> Conv1D -> LSTM -> BatchNorm -> Dropout -> Dense",
            "Table 1; Sec. 3.1.1",
            "Input -> Conv1D -> LSTM -> BatchNorm -> Dropout -> Dense",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "Conv1D filters",
            "32",
            PAPER_ARCH,
            str(cfg.conv_filters),
            "config.conv_filters",
            "Yes",
            config_field="conv_filters",
        ),
        row(
            "Conv1D kernel size",
            "3",
            PAPER_ARCH,
            str(cfg.conv_kernel),
            "config.conv_kernel",
            "Yes",
            config_field="conv_kernel",
        ),
        row(
            "Conv1D stride",
            "1",
            PAPER_ARCH,
            "1",
            "src/models/cnn_lstm.py (strides=1)",
            "Yes",
        ),
        row(
            "Conv1D padding",
            "causal",
            PAPER_ARCH,
            "causal",
            "src/models/cnn_lstm.py (padding='causal')",
            "Yes",
        ),
        row(
            "Conv1D activation",
            "ReLU",
            PAPER_ARCH,
            "ReLU",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "LSTM units",
            "128",
            PAPER_ARCH,
            str(cfg.lstm_units),
            "config.lstm_units",
            "Yes",
            config_field="lstm_units",
        ),
        row(
            "LSTM activation",
            "tanh",
            PAPER_ARCH,
            "tanh",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "Batch normalization",
            "Yes, after the LSTM",
            "Table 1; Sec. 3.1.1",
            "Yes, after the LSTM",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "Dropout rate",
            "0.2",
            PAPER_ARCH,
            str(cfg.dropout),
            "config.dropout",
            "Yes",
            config_field="dropout",
        ),
        row(
            "Dense units",
            "1 (the prediction-window size for one-step forecasting)",
            "Table 1; Sec. 3.2.2",
            "1",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "Dense activation",
            "ReLU",
            "Sec. 3.2.4",
            "ReLU",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "Loss",
            "Huber",
            PAPER_TRAINING,
            str(cfg.loss),
            "config.loss",
            "Yes",
            config_field="loss",
        ),
        row(
            "Optimizer",
            "Adam",
            PAPER_TRAINING,
            "Adam",
            "src/models/cnn_lstm.py",
            "Yes",
        ),
        row(
            "Learning rate",
            "0.0005",
            PAPER_TRAINING,
            str(cfg.learning_rate),
            "config.learning_rate",
            "Yes",
            config_field="learning_rate",
        ),
        row(
            "Batch size",
            "32",
            PAPER_TRAINING,
            str(cfg.batch_size),
            "config.batch_size",
            "Yes",
            config_field="batch_size",
        ),
        row(
            "Maximum epochs",
            "50",
            PAPER_TRAINING,
            str(cfg.max_epochs),
            "config.max_epochs",
            "Yes",
            config_field="max_epochs",
        ),
        row(
            "Early-stopping patience",
            "10",
            PAPER_TRAINING,
            str(cfg.patience),
            "config.patience",
            "Yes",
            config_field="patience",
        ),
        row(
            "Weight initialization",
            "Glorot-Xavier uniform for weights, zeros for biases",
            PAPER_TRAINING,
            "Keras defaults: kernel glorot_uniform, bias zeros",
            "src/models/cnn_lstm.py",
            "Yes",
            "Keras's default kernel initializer is glorot_uniform; the paper's "
            "own implementation also used Keras (Sec. 3.2.3).",
        ),
        row(
            "Shuffling",
            "No shuffling during training",
            PAPER_TRAINING,
            "No (shuffle=False)",
            "src/training/train.py",
            "Yes",
        ),
        row(
            "Train/validation/test split",
            "80/20; last 10% of the first 80% is validation (72/8/20)",
            "Sec. 3.2.1",
            f"{train_share:.0%} / {val_share:.0%} / {test_share:.0%} by rows "
            f"(train_frac={cfg.train_frac}, "
            f"val_frac_of_train={cfg.val_frac_of_train})",
            "config.train_frac; config.val_frac_of_train",
            "Yes",
            "Chronological split with no shuffling; the paper's fractions are "
            "reproduced.",
        ),
        row(
            "Scaler fit scope",
            "Training part",
            "Sec. 3.2.1; D-05",
            f"Train-only: first {train_share:.0%} of rows (scope=train); "
            "validation and test never used",
            "src/data/scaling.py; src/run_experiment.py",
            "No",
            "D-05: the scaler is fitted on the first 72% of rows only, "
            "excluding validation. RESULTS.md measures the paper's "
            "whole-series MinMax as a separate ablation.",
        ),
        row(
            "Missing volume values",
            "Incomplete rows removed",
            "Sec. 3.2.1; D-03",
            "9 missing Vol. values forward-filled from the previous day "
            "(no backfill)",
            "docs/dataset_report.md",
            "No",
            "D-03: the 9 gaps in Vol. are forward-filled instead of dropping "
            "rows, which preserves the time order and never uses future data.",
        ),
    ]


def render_layer_table(
    rows: Sequence[dict[str, Any]],
    cfg: Config | None = None,
    m: int = DEFAULT_M,
    n_features: int = DEFAULT_N_FEATURES,
) -> str:
    """Render the layer/shape/parameter table as a Markdown table."""
    if cfg is None:
        cfg = default_config()
    total = parameter_total(rows)
    trainable = sum(int(row["trainable"]) for row in rows)
    non_trainable = sum(int(row["non_trainable"]) for row in rows)

    lines = [
        "| Layer | Output shape | Params | Trainable | Non-trainable | How counted |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['layer']} | `{row['output_shape']}` | "
            f"{row['params']:,} | {row['trainable']:,} | "
            f"{row['non_trainable']:,} | {row['formula']} |"
        )
    lines.append(
        f"| **Total** | | **{total:,}** | **{trainable:,}** | "
        f"**{non_trainable:,}** | `model.count_params()` |"
    )
    return "\n".join(lines)


def render_hyperparameter_table(rows: Sequence[dict[str, Any]]) -> str:
    """Render the paper-versus-ours table as a Markdown table."""
    lines = [
        "| Parameter | Paper (source) | Ours (config/source) | Same? | "
        "Difference and reason |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        lines.append(
            f"| {row['parameter']} | {row['paper']} ({row['paper_source']}) | "
            f"{row['ours']} ({row['ours_source']}) | {row['same']} | "
            f"{row['reason']} |"
        )
    return "\n".join(lines)


def render_report(
    cfg: Config | None = None,
    m: int = DEFAULT_M,
    n_features: int = DEFAULT_N_FEATURES,
    layer_rows: Sequence[dict[str, Any]] | None = None,
    hyper_rows: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Return the full ``REPORT_MODEL.md`` text."""
    if cfg is None:
        cfg = default_config()
    if layer_rows is None:
        layer_rows = build_layer_rows(cfg, m=m, n_features=n_features)
    if hyper_rows is None:
        hyper_rows = build_hyperparameter_rows(cfg)

    total = parameter_total(layer_rows)
    trainable = sum(int(row["trainable"]) for row in layer_rows)
    non_trainable = sum(int(row["non_trainable"]) for row in layer_rows)
    layer_table = render_layer_table(layer_rows, cfg=cfg, m=m, n_features=n_features)
    hyper_table = render_hyperparameter_table(hyper_rows)

    parts: list[str] = [
        "# Report model material: CNN-LSTM architecture and hyperparameters",
        "",
        "This file is generated by `scripts/make_report_model.py`; do not edit it "
        "by hand. The layer sizes and parameter counts come from "
        f"`build_cnn_lstm(m={m}, n_features={n_features}, default_config())`; "
        "the \"ours\" hyperparameters come from `src/config.py::default_config()` "
        "and the model/training code.",
        "",
        "Paper values are from Song & Choi (2023), *Applied Sciences* 13(7), "
        "4644, DOI 10.3390/app13074644: Table 1 (model configuration) and "
        "Sec. 3.2.4 (experimental setting), with Sec. 3.1.1, 3.2.1 and 3.2.2 "
        "where a row needs them. The values were checked against the published "
        "article; page numbers are not reproduced here.",
        "",
        "Regenerate both this file and the PNG with:",
        "",
        "```bash",
        ".venv/bin/python scripts/make_report_model.py",
        ".venv/bin/python -m pytest -q tests/test_report_model.py",
        "```",
        "",
        "## Architecture block diagram",
        "",
        "```mermaid",
        "flowchart LR",
        f'    A["Input<br/>{m} × {n_features}<br/>0 params"] --> '
        'B["Conv1D<br/>32 filters, k=3<br/>causal, ReLU<br/>'
        f'{m} × {cfg.conv_filters}<br/>'
        f'{layer_rows[1]["params"]:,} params"]',
        f'    B --> C["LSTM<br/>{cfg.lstm_units} units, tanh<br/>'
        f'{cfg.lstm_units}<br/>{layer_rows[2]["params"]:,} params"]',
        f'    C --> D["BatchNorm<br/>{cfg.lstm_units}<br/>'
        f'{layer_rows[3]["params"]:,} params<br/>'
        f'({layer_rows[3]["trainable"]:,} trainable)"]',
        f'    D --> E["Dropout<br/>p={cfg.dropout}<br/>{cfg.lstm_units}<br/>'
        '0 params"]',
        f'    E --> F["Dense<br/>1 unit, ReLU<br/>1<br/>'
        f'{layer_rows[5]["params"]:,} params"]',
        "```",
        "",
        f"![CNN-LSTM block diagram](figures/cnn_lstm_block.png)",
        "",
        f"*Generated from `build_cnn_lstm({m}, {n_features}, cfg)` at "
        f"{DEFAULT_DPI} dpi. Shapes are for `m={m}` and `F={n_features}`; "
        "changing `m` changes only the first dimension of the Input and Conv1D "
        "outputs, not the parameter counts.*",
        "",
        "## Layer shapes and parameter counts",
        "",
        f"Built with `m={m}` and `F={n_features}`. Parameter counts are read "
        "from the Keras model (`count_params()` per layer, checked against "
        "`model.count_params()`).",
        "",
        layer_table,
        "",
        f"Model total: **{total:,} parameters**, of which **{trainable:,}** are "
        f"trainable and **{non_trainable:,}** are non-trainable (the "
        f"BatchNorm moving mean and moving variance). The closed forms are "
        f"Conv1D `F × k × filters + filters`, LSTM "
        f"`4 × units × (filters + units + 1)`, BatchNorm `4 × channels`, and "
        "Dense `units × output + output`.",
        "",
        "## Paper versus ours",
        "",
        "`Same? = Yes` means the value or choice matches the paper; `No` marks "
        "a difference and the last column gives the reason. Deviation IDs refer "
        "to the log in `docs/DEVIATIONS.md`; supporting measurements are in "
        "`docs/dataset_report.md` and `docs/RESULTS.md`.",
        "",
        hyper_table,
        "",
        "### Differences and their reasons",
        "",
        "- **D-01 (features):** no difference. The paper's six OHLMVC features "
        "(including Medium) are used; close is the target only.",
        "- **D-02 (dataset):** the paper uses DAX, DOW and S&P 500; this study "
        "uses EGX 30. Different market, period and size mean absolute errors "
        "are not comparable, only relative ordering is.",
        "- **D-03 (volume gaps):** the paper removes incomplete rows; this "
        "study forward-fills the 9 missing `Vol.` values from the previous day "
        "(no backfill), preserving the time order without using future data.",
        "- **D-04 (price column):** no difference. `Price` is the close; the "
        "`Change %` check in `docs/dataset_report.md` confirms it.",
        "- **D-05 (scaler fit):** the paper says \"training part\"; this study "
        "fits the scaler on the first 72% of rows only, excluding validation "
        "and test. `docs/RESULTS.md` measures the paper's whole-series MinMax "
        "as a separate ablation.",
        "",
        "`docs/DEVIATIONS.md` also records D-06 (framework: the paper used Keras "
        "2.4.3 / TensorFlow 2.3.1, Sec. 3.2.3, while this repo uses the pinned "
        "versions in `requirements.txt`) and D-07 (seeds/repeats: the paper "
        "likely reports a single run, while this study reports seed means). "
        "They are study-level differences, not architecture or hyperparameter "
        "changes, and are outside the D-01--D-05 set used in the table above.",
        "",
    ]
    return "\n".join(parts)


def draw_block_diagram(
    path: Path | str,
    cfg: Config | None = None,
    m: int = DEFAULT_M,
    n_features: int = DEFAULT_N_FEATURES,
    layer_rows: Sequence[dict[str, Any]] | None = None,
    dpi: int = DEFAULT_DPI,
) -> Path:
    """Draw the CNN-LSTM block diagram with matplotlib and save a PNG."""
    if cfg is None:
        cfg = default_config()
    if layer_rows is None:
        layer_rows = build_layer_rows(cfg, m=m, n_features=n_features)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    params = {row["layer"]: int(row["params"]) for row in layer_rows}
    trainable = {row["layer"]: int(row["trainable"]) for row in layer_rows}

    boxes = [
        (
            "Input",
            f"{m} × {n_features}\n0 params",
            "#dbeafe",
        ),
        (
            "Conv1D",
            f"{cfg.conv_filters} filters, k={cfg.conv_kernel}\n"
            f"causal, ReLU\n{m} × {cfg.conv_filters}\n"
            f"{params['Conv1D']:,} params",
            "#dcfce7",
        ),
        (
            "LSTM",
            f"{cfg.lstm_units} units, tanh\n{cfg.lstm_units}\n"
            f"{params['LSTM']:,} params",
            "#fef3c7",
        ),
        (
            "BatchNorm",
            f"{cfg.lstm_units}\n{params['BatchNormalization']:,} params\n"
            f"({trainable['BatchNormalization']:,} trainable)",
            "#fce7f3",
        ),
        (
            "Dropout",
            f"p={cfg.dropout}\n{cfg.lstm_units}\n0 params",
            "#ede9fe",
        ),
        (
            "Dense",
            f"1 unit, ReLU\n1\n{params['Dense']:,} params",
            "#fee2e2",
        ),
    ]

    fig, ax = plt.subplots(figsize=(16, 5.6))
    fig.subplots_adjust(left=0.02, right=0.98, top=0.84, bottom=0.16)
    ax.set_xlim(0.0, 7.4)
    ax.set_ylim(0.0, 2.4)
    ax.axis("off")

    width = 1.02
    height = 1.35
    y = 1.2
    xs = [0.65, 1.85, 3.05, 4.25, 5.45, 6.65]

    for (name, body, color), x in zip(boxes, xs):
        patch = FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.03,rounding_size=0.08",
            linewidth=1.4,
            edgecolor="#334155",
            facecolor=color,
        )
        ax.add_patch(patch)
        ax.text(
            x,
            y + 0.40,
            name,
            ha="center",
            va="center",
            fontsize=11,
            fontweight="bold",
            color="#0f172a",
        )
        ax.text(
            x,
            y - 0.15,
            body,
            ha="center",
            va="center",
            fontsize=8.6,
            color="#0f172a",
            linespacing=1.25,
        )

    for left, right in zip(xs[:-1], xs[1:]):
        arrow = FancyArrowPatch(
            (left + width / 2 + 0.02, y),
            (right - width / 2 - 0.02, y),
            arrowstyle="-|>",
            mutation_scale=17,
            linewidth=1.5,
            color="#475569",
        )
        ax.add_patch(arrow)

    total = parameter_total(layer_rows)
    fig.suptitle(
        f"CNN-LSTM for one-step-ahead close prediction (m={m}, F={n_features})",
        fontsize=14,
        fontweight="bold",
        y=0.93,
    )
    fig.text(
        0.5,
        0.055,
        f"Shapes are for m={m}, F={n_features}; changing m changes only the "
        f"first dimension. Total parameters: {total:,}.",
        ha="center",
        fontsize=9,
        color="#334155",
    )

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fig.savefig(path, dpi=dpi, bbox_inches="tight")
    finally:
        plt.close(fig)
    return path


def write_report(
    md_path: Path | str,
    png_path: Path | str,
    cfg: Config | None = None,
    m: int = DEFAULT_M,
    n_features: int = DEFAULT_N_FEATURES,
    dpi: int = DEFAULT_DPI,
) -> tuple[Path, Path]:
    """Write the Markdown report and the PNG diagram; return both paths."""
    if cfg is None:
        cfg = default_config()
    layer_rows = build_layer_rows(cfg, m=m, n_features=n_features)
    hyper_rows = build_hyperparameter_rows(cfg)

    md_path = Path(md_path)
    png_path = Path(png_path)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    png_path.parent.mkdir(parents=True, exist_ok=True)

    md_path.write_text(
        render_report(
            cfg,
            m=m,
            n_features=n_features,
            layer_rows=layer_rows,
            hyper_rows=hyper_rows,
        ),
        encoding="utf-8",
    )
    draw_block_diagram(
        png_path,
        cfg,
        m=m,
        n_features=n_features,
        layer_rows=layer_rows,
        dpi=dpi,
    )
    return md_path, png_path


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        prog="python scripts/make_report_model.py",
        description=(
            "Regenerate docs/REPORT_MODEL.md and the CNN-LSTM block diagram "
            "PNG from the config and the actual Keras model."
        ),
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=_REPO_ROOT / "docs" / "REPORT_MODEL.md",
        help="Markdown output path (default: docs/REPORT_MODEL.md)",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=_REPO_ROOT / "docs" / "figures" / "cnn_lstm_block.png",
        help="PNG output path (default: docs/figures/cnn_lstm_block.png)",
    )
    parser.add_argument(
        "--m",
        type=int,
        default=DEFAULT_M,
        help=f"look-back window used in the diagram (default: {DEFAULT_M})",
    )
    parser.add_argument(
        "--n-features",
        type=int,
        default=DEFAULT_N_FEATURES,
        help=f"number of input features (default: {DEFAULT_N_FEATURES})",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=DEFAULT_DPI,
        help=f"PNG resolution (default: {DEFAULT_DPI})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the report generator and return the process exit code."""
    args = build_parser().parse_args(argv)
    md_path, png_path = write_report(
        args.out_md,
        args.out_png,
        m=args.m,
        n_features=args.n_features,
        dpi=args.dpi,
    )
    print(f"wrote {md_path}")
    print(f"wrote {png_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
