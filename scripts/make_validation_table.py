"""Build the validation-window grid table from ``results/summary_val.csv``.

The script reads the validation summary files only; no metric is typed in by
hand and nothing is trained or evaluated.  It writes
``docs/tables/validation_grid.md`` with

* the mean and sample standard deviation (``ddof = 1``) of
  ``val_RMSE_price`` and ``val_MAE_price`` per model and window ``m`` for the
  corrected grid (seeds 0-4, ``n = 5``),
* the window chosen for the protocol: the lowest mean ``val_RMSE_price`` for
  the CNN-LSTM, and
* the bonus variant's validation summary as a separate small table.

Usage::

    .venv/bin/python scripts/make_validation_table.py
    .venv/bin/python scripts/make_validation_table.py --out /tmp/validation.md
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_SUMMARY = Path("results/summary_val.csv")
DEFAULT_BONUS_SUMMARY = Path("results/bonus/summary_val.csv")
DEFAULT_OUT = Path("docs/tables/validation_grid.md")

MODELS: tuple[str, ...] = ("cnn_lstm", "baseline")
RMSE_COLUMN = "val_RMSE_price"
MAE_COLUMN = "val_MAE_price"
PRIMARY_MODEL = "cnn_lstm"


@dataclass(frozen=True)
class Stat:
    """Sample summary of one metric for one (model, m) group."""

    n: int
    mean: float
    std: float


def compute_stats(values: Iterable[float]) -> Stat:
    """Return ``n``, the mean and the sample std (``ddof = 1``).

    A single value has no spread, so its standard deviation is zero.
    """
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("cannot summarise an empty sequence")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return Stat(n=int(array.size), mean=mean, std=std)


def read_grid(path: Path) -> list[dict[str, object]]:
    """Read a validation summary CSV into typed dictionaries."""
    rows: list[dict[str, object]] = []
    with Path(path).open(newline="", encoding="utf-8") as handle:
        for raw in csv.DictReader(handle):
            rows.append(
                {
                    "model": str(raw["model"]),
                    "m": int(raw["m"]),
                    "seed": int(raw["seed"]),
                    "val_MAE_price": float(raw[MAE_COLUMN]),
                    "val_RMSE_price": float(raw[RMSE_COLUMN]),
                }
            )
    return rows


def group_rows(
    rows: Sequence[dict[str, object]],
) -> dict[tuple[str, int], list[dict[str, object]]]:
    """Group rows by ``(model, m)``, keeping first-seen model order."""
    grouped: dict[tuple[str, int], list[dict[str, object]]] = {}
    for row in rows:
        key = (str(row["model"]), int(row["m"]))
        grouped.setdefault(key, []).append(row)
    return grouped


def summarise(
    rows: Sequence[dict[str, object]],
) -> dict[tuple[str, int], dict[str, Stat]]:
    """Return ``(model, m) -> {RMSE_COLUMN: Stat, MAE_COLUMN: Stat}``."""
    summary: dict[tuple[str, int], dict[str, Stat]] = {}
    for key, group in group_rows(rows).items():
        summary[key] = {
            RMSE_COLUMN: compute_stats(
                float(row[RMSE_COLUMN]) for row in group
            ),
            MAE_COLUMN: compute_stats(float(row[MAE_COLUMN]) for row in group),
        }
    return summary


def choose_window(
    summary: dict[tuple[str, int], dict[str, Stat]],
    model: str = PRIMARY_MODEL,
    metric: str = RMSE_COLUMN,
) -> int | None:
    """Return the ``m`` with the lowest mean metric for ``model``."""
    candidates = [
        (stats[metric].mean, m)
        for (name, m), stats in summary.items()
        if name == model and metric in stats
    ]
    if not candidates:
        return None
    return min(candidates)[1]


def _model_order(model: str) -> tuple[int, str]:
    """Put the protocol models first, then any extras alphabetically."""
    if model in MODELS:
        return (MODELS.index(model), model)
    return (len(MODELS), model)


def _format(stat: Stat) -> str:
    """Format one ``mean ± sample std`` cell."""
    return f"{stat.mean:,.1f} ± {stat.std:,.1f}"


def _table(
    summary: dict[tuple[str, int], dict[str, Stat]],
) -> str:
    """Render the mean/std table for one summary."""
    lines = [
        "| Model | m | n | val RMSE (price) | val MAE (price) |",
        "|---|---:|---:|---:|---:|",
    ]
    for (model, m) in sorted(
        summary, key=lambda key: (_model_order(key[0]), key[1])
    ):
        stats = summary[(model, m)]
        lines.append(
            f"| {model} | {m} | {stats[RMSE_COLUMN].n} | "
            f"{_format(stats[RMSE_COLUMN])} | "
            f"{_format(stats[MAE_COLUMN])} |"
        )
    return "\n".join(lines)


def render_markdown(
    summary: dict[tuple[str, int], dict[str, Stat]],
    bonus_summary: dict[tuple[str, int], dict[str, Stat]],
    *,
    chosen_m: int | None = None,
) -> str:
    """Render the complete validation-grid document."""
    if chosen_m is None:
        chosen_m = choose_window(summary)

    if chosen_m is None:
        chosen_line = (
            "**Chosen protocol window:** not available (no CNN-LSTM rows)."
        )
    else:
        chosen = summary.get((PRIMARY_MODEL, chosen_m), {}).get(RMSE_COLUMN)
        detail = (
            f"mean val RMSE = {chosen.mean:,.1f}, n = {chosen.n}"
            if chosen is not None
            else "no summary"
        )
        chosen_line = (
            "**Chosen protocol window (lowest mean validation RMSE for "
            f"CNN-LSTM): m = {chosen_m}** ({detail}). "
            "The CNN-LSTM and LSTM baseline use this window."
        )

    return (
        "# Validation grid (EGX 30, price scale)\n\n"
        "Every value is read from `results/summary_val.csv` by "
        "`scripts/make_validation_table.py`; no number is typed in by hand. "
        "Cells are the mean ± sample standard deviation (`ddof = 1`) over the "
        "seeds present, `n = 5` for seeds 0-4. Errors are in EGX 30 points.\n\n"
        f"{chosen_line}\n\n"
        "## Corrected grid: CNN-LSTM and LSTM baseline\n\n"
        f"{_table(summary)}\n\n"
        "The protocol window is selected on validation only: it is the "
        "CNN-LSTM window with the lowest mean `val_RMSE_price` across seeds "
        "0-4. The test set is not used for this choice.\n\n"
        "## Bonus variant validation (m = 5, pre-registered)\n\n"
        "The bonus change-target variant uses its own validation summary "
        "(`results/bonus/summary_val.csv`); it is shown separately and is not "
        "part of the protocol window selection.\n\n"
        f"{_table(bonus_summary)}\n"
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the validation-table script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/make_validation_table.py",
        description="Write the validation grid table from summary_val.csv.",
    )
    parser.add_argument(
        "--summary",
        type=Path,
        default=None,
        help=f"corrected summary CSV (default: <repo>/{DEFAULT_SUMMARY})",
    )
    parser.add_argument(
        "--bonus-summary",
        type=Path,
        default=None,
        help=(
            "bonus summary CSV "
            f"(default: <repo>/{DEFAULT_BONUS_SUMMARY})"
        ),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Markdown output path (default: {DEFAULT_OUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Read both summaries, print the grid, write the Markdown, return 0."""
    args = build_parser().parse_args(argv)

    summary_path = (
        Path(args.summary)
        if args.summary is not None
        else _REPO_ROOT / DEFAULT_SUMMARY
    )
    bonus_path = (
        Path(args.bonus_summary)
        if args.bonus_summary is not None
        else _REPO_ROOT / DEFAULT_BONUS_SUMMARY
    )
    out_path = Path(args.out) if args.out is not None else _REPO_ROOT / DEFAULT_OUT

    summary = summarise(read_grid(summary_path))
    bonus_summary = summarise(read_grid(bonus_path))
    chosen_m = choose_window(summary)

    markdown = render_markdown(
        summary, bonus_summary, chosen_m=chosen_m
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    print(_table(summary))
    print()
    print("Bonus validation:")
    print(_table(bonus_summary))
    print()
    if chosen_m is None:
        print("Chosen protocol window: not available")
    else:
        chosen = summary[(PRIMARY_MODEL, chosen_m)][RMSE_COLUMN]
        print(
            f"Chosen protocol window: m = {chosen_m} "
            f"(mean val RMSE price {chosen.mean:,.1f} ± {chosen.std:,.1f}, "
            f"n = {chosen.n})"
        )
        for (model, m), stats in sorted(
            summary.items(), key=lambda item: (_model_order(item[0][0]), item[0][1])
        ):
            print(
                f"  {model} m={m}: n={stats[RMSE_COLUMN].n} "
                f"RMSE {stats[RMSE_COLUMN].mean:,.1f} ± "
                f"{stats[RMSE_COLUMN].std:,.1f}, "
                f"MAE {stats[MAE_COLUMN].mean:,.1f} ± "
                f"{stats[MAE_COLUMN].std:,.1f}"
            )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
