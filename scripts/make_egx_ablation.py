"""Build the EGX scaling-ablation table (train-only vs whole-series scaling).

For ``m`` in 5, 21 and 42 the script compares

* the corrected protocol runs with train-only scaling in
  ``results/cnn_lstm_m<m>_s*/test_final.json`` (shown if present, otherwise
  reported as missing), and
* the paper-style whole-series scaling in
  ``results/egx_scope_all/cnn_lstm_m<m>_s*/test_final.json``.

Only price-scale MAE and RMSE are tabulated, because the two scalings have
different MinMax ranges and their scaled values are not comparable.  Cells are
the mean ± sample standard deviation (``ddof = 1``) over the seeds present,
with ``n`` shown.

The script reads JSON only; it never trains, evaluates a test set or writes
into ``results/``.

Usage::

    .venv/bin/python scripts/make_egx_ablation.py
    .venv/bin/python scripts/make_egx_ablation.py --out /tmp/egx.md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RESULTS = Path("results")
DEFAULT_OUT = Path("docs/tables/egx_ablation.md")

MODEL = "cnn_lstm"
WINDOWS: tuple[int, ...] = (5, 21, 42)
PROTOCOL_LABEL = "Train-only scaling (protocol)"
SCOPE_ALL_LABEL = "Whole-series scaling (scope all)"


@dataclass(frozen=True)
class Stat:
    """Sample summary of one metric for one group of seeds."""

    n: int
    mean: float
    std: float


@dataclass(frozen=True)
class Row:
    """One table row: a scaling, a window and its price-scale summary."""

    scaling: str
    m: int
    mae: Stat | None
    rmse: Stat | None
    scope: str | None
    note: str | None = None

    @property
    def available(self) -> bool:
        return self.mae is not None and self.rmse is not None


def compute_stats(values: Iterable[float]) -> Stat:
    """Return ``n``, mean and sample std (``ddof = 1``)."""
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("cannot summarise an empty sequence")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return Stat(n=int(array.size), mean=mean, std=std)


def discover_runs(root: Path, m: int) -> dict[int, Path]:
    """Return ``seed -> test_final.json`` for ``cnn_lstm@m`` under ``root``."""
    runs: dict[int, Path] = {}
    pattern = f"{MODEL}_m{m}_s*/test_final.json"
    for path in Path(root).glob(pattern):
        seed = int(path.parent.name.rsplit("_s", 1)[1])
        runs[seed] = path
    return dict(sorted(runs.items()))


def load_price_metrics(path: Path) -> dict[str, float]:
    """Read price-scale MAE and RMSE from a ``test_final.json``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload["metrics"]["price"]
    return {"MAE": float(values["MAE"]), "RMSE": float(values["RMSE"])}


def read_scope(path: Path) -> str | None:
    """Return the recorded ``scaler_scope`` from a run, if present."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    scope = payload.get("scaler_scope")
    return str(scope) if scope is not None else None


def summarise_runs(run_paths: dict[int, Path]) -> tuple[Stat, Stat, str | None]:
    """Return ``(MAE, RMSE, scaler_scope)`` over the runs, or raise if empty."""
    if not run_paths:
        raise ValueError("cannot summarise an empty run set")
    metrics = [load_price_metrics(path) for path in run_paths.values()]
    mae = compute_stats(row["MAE"] for row in metrics)
    rmse = compute_stats(row["RMSE"] for row in metrics)
    scope = read_scope(next(iter(run_paths.values())))
    return mae, rmse, scope


def build_rows(results_dir: Path) -> list[Row]:
    """Build the protocol and scope-all rows for every window."""
    scope_root = Path(results_dir) / "egx_scope_all"
    rows: list[Row] = []
    for m in WINDOWS:
        protocol_runs = discover_runs(results_dir, m)
        if protocol_runs:
            mae, rmse, scope = summarise_runs(protocol_runs)
            note = None
        else:
            mae = rmse = None
            scope = None
            note = "missing (no test_final.json)"
        rows.append(
            Row(
                scaling=PROTOCOL_LABEL,
                m=m,
                mae=mae,
                rmse=rmse,
                scope=scope,
                note=note,
            )
        )

        scope_runs = discover_runs(scope_root, m)
        if scope_runs:
            mae, rmse, scope = summarise_runs(scope_runs)
            note = None
        else:
            mae = rmse = None
            scope = None
            note = "missing (no test_final.json)"
        rows.append(
            Row(
                scaling=SCOPE_ALL_LABEL,
                m=m,
                mae=mae,
                rmse=rmse,
                scope=scope,
                note=note,
            )
        )
    return rows


def _format_stat(stat: Stat | None) -> str:
    """Format ``mean ± sample std`` or the missing marker."""
    if stat is None:
        return "--"
    return f"{stat.mean:,.1f} ± {stat.std:,.1f}"


def _table(rows: Sequence[Row]) -> str:
    """Render the price-scale ablation table."""
    lines = [
        "| Scaling | m | n | MAE (price) | RMSE (price) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in rows:
        n = str(row.mae.n) if row.mae is not None else "--"
        lines.append(
            f"| {row.scaling} | {row.m} | {n} | "
            f"{_format_stat(row.mae)} | {_format_stat(row.rmse)} |"
        )
    return "\n".join(lines)


def _missing_windows(rows: Sequence[Row], scaling: str) -> list[int]:
    """Return the windows with no runs for ``scaling``."""
    return [
        row.m
        for row in rows
        if row.scaling == scaling and not row.available
    ]


def render_markdown(rows: Sequence[Row]) -> str:
    """Render the complete EGX ablation document."""
    protocol_missing = _missing_windows(rows, PROTOCOL_LABEL)
    scope_missing = _missing_windows(rows, SCOPE_ALL_LABEL)

    if protocol_missing:
        missing_text = (
            "The corrected protocol test runs are present for "
            + ", ".join(
                f"m = {row.m}"
                for row in rows
                if row.scaling == PROTOCOL_LABEL and row.available
            )
            + "; they are missing for "
            + ", ".join(f"m = {m}" for m in protocol_missing)
            + " (the corrected run kept those windows for validation only, so "
            "the `results/cnn_lstm_m<m>_s*` folders have no `test_final.json`)."
        )
    else:
        missing_text = "The corrected protocol test runs are present for every window."

    if scope_missing:
        missing_text += (
            " The whole-series runs are missing for "
            + ", ".join(f"m = {m}" for m in scope_missing)
            + "."
        )

    return (
        "# EGX scaling ablation (CNN-LSTM, price scale)\n\n"
        "Every value is read by `scripts/make_egx_ablation.py` from saved "
        "`test_final.json` files; no number is typed in by hand. Cells are the "
        "mean ± sample standard deviation (`ddof = 1`) over the seeds present, "
        "and `n` is shown. Errors are in EGX 30 points.\n\n"
        f"{_table(rows)}\n\n"
        f"{missing_text}\n\n"
        "Only the price scale is shown. The two scalings have different MinMax "
        "ranges, so their scaled-scale values are not comparable; the price "
        "scale is the fair comparison. The scope-all runs are the paper-style "
        "whole-series scaling, kept as an ablation and never mixed into the "
        "protocol table.\n"
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the ablation script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/make_egx_ablation.py",
        description="Write the EGX scaling-ablation table from JSON.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help=f"root results directory (default: <repo>/{DEFAULT_RESULTS})",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Markdown output path (default: {DEFAULT_OUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build the rows, print them, write the Markdown, return 0."""
    args = build_parser().parse_args(argv)

    results_dir = (
        Path(args.results_dir)
        if args.results_dir is not None
        else _REPO_ROOT / DEFAULT_RESULTS
    )
    out_path = Path(args.out) if args.out is not None else _REPO_ROOT / DEFAULT_OUT

    rows = build_rows(results_dir)
    markdown = render_markdown(rows)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    print(_table(rows))
    print()
    for row in rows:
        if row.available:
            print(
                f"{row.scaling}, m={row.m}, n={row.mae.n}: "
                f"MAE {row.mae.mean:,.1f} ± {row.mae.std:,.1f}, "
                f"RMSE {row.rmse.mean:,.1f} ± {row.rmse.std:,.1f} "
                f"(scaler_scope={row.scope})"
            )
        else:
            print(f"{row.scaling}, m={row.m}: {row.note}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
