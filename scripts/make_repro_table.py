"""Build the 27-cell paper-reproduction comparison table.

The paper values are the CNN-LSTM rows of Song & Choi (2023), Table 3
(one-step), on the scaled scale.  They were copied from
``docs/REPRODUCTION.md`` (which matches the older helper
``/tmp/claude-1000/make_repro.py``); they are not invented here.  Our values
are recomputed from the corrected runs in
``results/paper/<key>/cnn_lstm_m<m>_s<seed>/test_final.json`` as the mean over
seeds 0-2 on the scaled scale.

The script writes ``docs/tables/paper_repro.md`` with the paper and our values,
the ratio, a lower/higher flag per cell, and the summary counts (number of
cells where ours is lower, median ratio and geometric-mean ratio) computed by
code.  It never trains and never evaluates a test set.

Usage::

    .venv/bin/python scripts/make_repro_table.py
    .venv/bin/python scripts/make_repro_table.py --out /tmp/repro.md
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_RESULTS = Path("results")
DEFAULT_OUT = Path("docs/tables/paper_repro.md")

WINDOWS: tuple[int, ...] = (5, 21, 42)
#: Seeds the reproduction comparison is defined over.
SEEDS: tuple[int, ...] = (0, 1, 2)

#: ``(key, m) -> (paper MSE, paper MAE)``, Song & Choi (2023) Table 3,
#: CNN-LSTM, one-step, scaled scale.
#:
#: Source: ``docs/REPRODUCTION.md`` (full 27-cell table).  The same constants
#: appear in ``/tmp/claude-1000/make_repro.py``; both were checked against the
#: rendered paper table and agree.  Do not edit these from model output.
PAPER_TABLE3: dict[tuple[str, int], tuple[float, float]] = {
    ("dax_long", 5): (0.0079, 0.0827),
    ("dow_long", 5): (0.0004, 0.0162),
    ("sp500_long", 5): (0.0040, 0.0600),
    ("dax_s1", 5): (0.0539, 0.2120),
    ("dow_s1", 5): (0.0154, 0.1188),
    ("sp500_s1", 5): (0.1333, 0.3520),
    ("dax_s2", 5): (0.0868, 0.2909),
    ("dow_s2", 5): (0.0045, 0.0650),
    ("sp500_s2", 5): (0.0032, 0.0544),
    ("dax_long", 21): (0.0078, 0.0742),
    ("dow_long", 21): (0.0159, 0.1178),
    ("sp500_long", 21): (0.0033, 0.0473),
    ("dax_s1", 21): (0.0632, 0.2296),
    ("dow_s1", 21): (0.0148, 0.1177),
    ("sp500_s1", 21): (0.1074, 0.3223),
    ("dax_s2", 21): (0.1507, 0.3865),
    ("dow_s2", 21): (0.1950, 0.4398),
    ("sp500_s2", 21): (0.2035, 0.4479),
    ("dax_long", 42): (0.0025, 0.0453),
    ("dow_long", 42): (0.0342, 0.1844),
    ("sp500_long", 42): (0.0210, 0.1428),
    ("dax_s1", 42): (0.0496, 0.1883),
    ("dow_s1", 42): (0.0783, 0.2781),
    ("sp500_s1", 42): (0.0392, 0.1910),
    ("dax_s2", 42): (0.0833, 0.2855),
    ("dow_s2", 42): (0.0759, 0.2738),
    ("sp500_s2", 42): (0.0004, 0.0152),
}

#: Display order and labels, matching ``docs/REPRODUCTION.md``.
DATASETS: tuple[tuple[str, str], ...] = (
    ("dax_long", "DAX 2014-19"),
    ("dow_long", "DOW 2000-19"),
    ("sp500_long", "S&P500 2000-19"),
    ("dax_s1", "DAX 2017-19"),
    ("dow_s1", "DOW 2017-19"),
    ("sp500_s1", "S&P500 2017-19"),
    ("dax_s2", "DAX 2019-21"),
    ("dow_s2", "DOW 2019-21"),
    ("sp500_s2", "S&P500 2019-21"),
)


@dataclass(frozen=True)
class Stat:
    """Sample summary over the seeds of one cell."""

    n: int
    mean: float
    std: float


@dataclass(frozen=True)
class RatioSummary:
    """Counts and central tendency of ``ours / paper`` over the cells."""

    lower: int
    total: int
    median: float
    geometric_mean: float


def compute_stats(values: Iterable[float]) -> Stat:
    """Return ``n``, mean and sample std (``ddof = 1``) for ``values``."""
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("cannot summarise an empty sequence")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return Stat(n=int(array.size), mean=mean, std=std)


def load_scaled_metrics(path: Path) -> dict[str, float]:
    """Read the scaled-scale MSE and MAE from a ``test_final.json``."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload["metrics"]["scaled"]
    return {"MSE": float(values["MSE"]), "MAE": float(values["MAE"])}


def cell_runs(paper_root: Path, key: str, m: int) -> list[Path]:
    """Return the seeds 0-2 runs for one dataset/window cell, in seed order."""
    pattern = f"{key}/cnn_lstm_m{m}_s*/test_final.json"
    paths = sorted(
        Path(paper_root).glob(pattern),
        key=lambda path: int(path.parent.name.rsplit("_s", 1)[1]),
    )
    return [
        path
        for path in paths
        if int(path.parent.name.rsplit("_s", 1)[1]) in SEEDS
    ]


def build_cells(
    paper_root: Path,
    datasets: Sequence[tuple[str, str]] = DATASETS,
    windows: Sequence[int] = WINDOWS,
) -> list[dict[str, object]]:
    """Build one record per dataset/window cell from our saved runs.

    Raises ``FileNotFoundError`` if a requested cell has no runs, because a
    silently missing cell would corrupt the summary counts.
    """
    cells: list[dict[str, object]] = []
    for m in windows:
        for key, label in datasets:
            runs = cell_runs(paper_root, key, m)
            if not runs:
                raise FileNotFoundError(
                    f"no runs for paper cell {key!r} at m={m} under {paper_root}"
                )
            metrics = [load_scaled_metrics(path) for path in runs]
            paper_mse, paper_mae = PAPER_TABLE3[(key, m)]
            cells.append(
                {
                    "key": key,
                    "dataset": label,
                    "m": m,
                    "paper_mse": paper_mse,
                    "paper_mae": paper_mae,
                    "our_mse": compute_stats(row["MSE"] for row in metrics),
                    "our_mae": compute_stats(row["MAE"] for row in metrics),
                    "seeds": tuple(
                        int(path.parent.name.rsplit("_s", 1)[1])
                        for path in runs
                    ),
                }
            )
    return cells


def ratio_summary(cells: Sequence[dict[str, object]], metric: str) -> RatioSummary:
    """Compute lower count, median and geometric-mean ratio for ``metric``.

    ``metric`` is ``"mse"`` or ``"mae"`` and selects the matching paper/our
    keys.  A ratio below one means ours is lower than the paper's.
    """
    ratios: list[float] = []
    lower = 0
    for cell in cells:
        paper = float(cell[f"paper_{metric}"])
        ours = float(cell[f"our_{metric}"].mean)  # type: ignore[union-attr]
        if paper <= 0.0 or not math.isfinite(paper):
            raise ValueError(f"paper {metric} must be positive, got {paper!r}")
        ratio = ours / paper
        ratios.append(ratio)
        if ours < paper:
            lower += 1
    array = np.asarray(ratios, dtype=np.float64)
    return RatioSummary(
        lower=lower,
        total=len(ratios),
        median=float(np.median(array)),
        geometric_mean=float(np.exp(np.mean(np.log(array)))),
    )


def _flag(paper: float, ours: float) -> str:
    """Return ``lower``/``higher``/``equal`` for ours against the paper."""
    if ours < paper:
        return "lower"
    if ours > paper:
        return "higher"
    return "equal"


def _format_stat(stat: Stat) -> str:
    """Format ``mean ± sample std`` with four decimals."""
    return f"{stat.mean:.4f} ± {stat.std:.4f}"


def _metric_table(cells: Sequence[dict[str, object]], metric: str) -> str:
    """Render one metric table with ratio and lower/higher flag."""
    upper = metric.upper()
    lines = [
        f"| Dataset | m | Paper {upper} | Our {upper} (mean ± sd) | "
        f"Ratio ours/paper | Flag |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for cell in cells:
        paper = float(cell[f"paper_{metric}"])
        ours = float(cell[f"our_{metric}"].mean)  # type: ignore[union-attr]
        lines.append(
            f"| {cell['dataset']} | {cell['m']} | {paper:.4f} | "
            f"{_format_stat(cell[f'our_{metric}'])} | "  # type: ignore[arg-type]
            f"{ours / paper:.2f} | {_flag(paper, ours)} |"
        )
    return "\n".join(lines)


def render_markdown(cells: Sequence[dict[str, object]]) -> str:
    """Render the complete 27-cell comparison and its summary."""
    mse = ratio_summary(cells, "mse")
    mae = ratio_summary(cells, "mae")
    runs = sum(int(cell["our_mse"].n) for cell in cells)  # type: ignore[union-attr]
    return (
        "# Paper reproduction: paper Table 3 vs our corrected runs\n\n"
        "The paper values are the CNN-LSTM one-step rows of Song & Choi (2023), "
        "Table 3, copied from `docs/REPRODUCTION.md` (they also appear in "
        "`/tmp/claude-1000/make_repro.py`); they are not invented. Our values "
        "are the mean over seeds 0-2 from the corrected runs in "
        "`results/paper/<key>/cnn_lstm_m<m>_s<seed>/test_final.json`, on the "
        "scaled scale (the paper's MinMax fitted on the whole series).\n\n"
        "A ratio below one means ours is lower than the paper's. Each cell "
        "has three seeds; `n` is shown in the summary below.\n\n"
        f"Cells: {len(cells)} (9 datasets x 3 windows); runs: {runs} "
        "(3 seeds per cell).\n\n"
        "## MSE\n\n"
        f"{_metric_table(cells, 'mse')}\n\n"
        "## MAE\n\n"
        f"{_metric_table(cells, 'mae')}\n\n"
        "## Summary (computed by code)\n\n"
        f"- MSE: ours lower in **{mse.lower} of {mse.total}** cells.\n"
        f"- MAE: ours lower in **{mae.lower} of {mae.total}** cells.\n"
        f"- MSE ratio ours/paper: median **{mse.median:.2f}**, "
        f"geometric mean **{mse.geometric_mean:.2f}**.\n"
        f"- MAE ratio ours/paper: median **{mae.median:.2f}**, "
        f"geometric mean **{mae.geometric_mean:.2f}**.\n"
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the reproduction-table script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/make_repro_table.py",
        description="Write the 27-cell paper comparison from results/paper.",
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
    """Build the cells, print the summary, write the Markdown, return 0."""
    args = build_parser().parse_args(argv)

    results_dir = (
        Path(args.results_dir)
        if args.results_dir is not None
        else _REPO_ROOT / DEFAULT_RESULTS
    )
    out_path = Path(args.out) if args.out is not None else _REPO_ROOT / DEFAULT_OUT

    cells = build_cells(results_dir / "paper")
    mse = ratio_summary(cells, "mse")
    mae = ratio_summary(cells, "mae")
    markdown = render_markdown(cells)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    runs = sum(int(cell["our_mse"].n) for cell in cells)  # type: ignore[union-attr]
    print(f"Cells: {len(cells)}; runs: {runs}")
    print(f"MSE: ours lower in {mse.lower}/{mse.total} cells")
    print(f"MAE: ours lower in {mae.lower}/{mae.total} cells")
    print(
        f"MSE ratio ours/paper: median {mse.median:.2f}, "
        f"geometric mean {mse.geometric_mean:.2f}"
    )
    print(
        f"MAE ratio ours/paper: median {mae.median:.2f}, "
        f"geometric mean {mae.geometric_mean:.2f}"
    )
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
