"""Report the chronological split sizes, dates and raw-row coverage (R28).

For every configured window length ``m`` the script runs the *same* pipeline as
the experiment runner: :func:`src.data.loading.load_raw` and
:func:`src.data.loading.clean`, :func:`src.data.features.build_features`,
:func:`src.data.windows.make_windows` and
:func:`src.data.windows.chronological_split`. It never trains, never evaluates
the test set and never writes into ``results/``.

For each split the reported numbers are:

* ``windows`` -- the number of window samples assigned to the split;
* ``first target date`` / ``last target date`` -- the boundary dates recorded
  by :func:`src.data.windows.chronological_split` for the first and last target
  row of the split;
* ``raw rows covered`` -- the number of contiguous raw CSV rows touched by the
  split's windows, counting the ``m - 1`` history rows of the first window and
  the target row of the last window, i.e.
  ``last_target_index + 1 - (first_target_index - m + 1) + 1``.

Usage::

    .venv/bin/python scripts/split_counts.py
    .venv/bin/python scripts/split_counts.py --out /tmp/split_counts.md
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:  # pragma: no cover - only for direct CLI use
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import Config, default_config  # noqa: E402
from src.data.features import build_features  # noqa: E402
from src.data.loading import clean, load_raw  # noqa: E402
from src.data.windows import chronological_split, make_windows  # noqa: E402

SPLIT_KEYS: tuple[str, ...] = ("train", "val", "test")
SPLIT_LABELS: dict[str, str] = {
    "train": "train",
    "val": "validation",
    "test": "test",
}

#: Expected counts for the default data set at ``m=5`` (cross-check, not forced).
EXPECTED_M5: dict[str, int] = {"train": 2157, "val": 240, "test": 599}

DEFAULT_OUT = Path("docs/tables/split_counts.md")


@dataclass(frozen=True)
class SplitCount:
    """One row of the split-count table."""

    windows: int
    first_target_date: pd.Timestamp
    last_target_date: pd.Timestamp
    rows_covered: int


def compute_split_counts(
    clean_df: pd.DataFrame, m: int, cfg: Config | None = None
) -> dict[str, SplitCount]:
    """Return window counts, target-date bounds and raw-row coverage per split.

    The pipeline is exactly the runner's data path, minus scaling and training.
    The target of a window whose last known row is ``t`` is ``Price[t + 1]``, so
    its date is the clean frame's date at row ``t + 1``.
    """
    if cfg is None:
        cfg = default_config()

    features, target, dates = build_features(clean_df, cfg.features)
    xw, yw, idx = make_windows(features, target, m)
    split = chronological_split(xw, yw, idx, dates, cfg)

    counts: dict[str, SplitCount] = {}
    for key in SPLIT_KEYS:
        part_idx = pd.Index(split[key]["idx"])
        first_idx = int(part_idx[0])
        last_idx = int(part_idx[-1])
        first_input_row = first_idx - (m - 1)
        last_target_row = last_idx + 1
        first_date, last_date = split["boundaries"][key]
        counts[key] = SplitCount(
            windows=int(len(part_idx)),
            first_target_date=pd.Timestamp(first_date),
            last_target_date=pd.Timestamp(last_date),
            rows_covered=int(last_target_row - first_input_row + 1),
        )
    return counts


def _format_date(value: pd.Timestamp) -> str:
    return value.strftime("%Y-%m-%d")


def build_table(counts_by_m: dict[int, dict[str, SplitCount]]) -> str:
    """Render the Markdown table for every ``m`` in ascending order."""
    lines = [
        "| m | Split | Windows | First target date | Last target date | Raw CSV rows covered |",
        "|---:|---|---:|---|---|---:|",
    ]
    for m in sorted(counts_by_m):
        for key in SPLIT_KEYS:
            row = counts_by_m[m][key]
            lines.append(
                f"| {m} | {SPLIT_LABELS[key]} | {row.windows:,} | "
                f"{_format_date(row.first_target_date)} | "
                f"{_format_date(row.last_target_date)} | {row.rows_covered:,} |"
            )
    return "\n".join(lines)


def find_mismatches(
    counts_by_m: dict[int, dict[str, SplitCount]],
    expected: dict[str, int] | None = None,
    m: int = 5,
) -> list[str]:
    """Return human-readable differences from ``expected`` (never raises)."""
    expected = EXPECTED_M5 if expected is None else expected
    if m not in counts_by_m:
        return [f"m={m} was not computed"]

    mismatches: list[str] = []
    for key, wanted in expected.items():
        got = counts_by_m[m][key].windows
        if got != wanted:
            mismatches.append(
                f"m={m} {SPLIT_LABELS[key]}: expected {wanted:,} windows, got {got:,}"
            )
    return mismatches


def build_markdown(counts_by_m: dict[int, dict[str, SplitCount]]) -> str:
    """Return the complete Markdown document, table plus a short definition."""
    table = build_table(counts_by_m)
    return (
        "# Split counts\n\n"
        "A window for target row `t` uses `m` input rows `X[t - m + 1 : t + 1]` "
        "and the next-day close `Price[t + 1]` as its label. The first and last "
        "target dates are the boundary dates returned by the split for each "
        "split's first and last target row. Raw CSV rows covered counts the "
        "contiguous rows touched by a split, including the `m - 1` history rows "
        "of its first window and the target row of its last window, so adjacent "
        "splits overlap by `m` rows (the previous split's last target row is "
        "part of the next split's first window).\n\n"
        f"{table}\n"
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the split-count script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/split_counts.py",
        description="Print and write the chronological split counts and dates.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="raw CSV path (default: config.raw_csv under the repo root)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Markdown output path (default: {DEFAULT_OUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Compute the counts, print them, write the table and return an exit code."""
    args = build_parser().parse_args(argv)

    cfg = default_config()
    csv_path = Path(args.csv) if args.csv is not None else _REPO_ROOT / cfg.raw_csv
    out_path = Path(args.out) if args.out is not None else _REPO_ROOT / DEFAULT_OUT

    clean_df = clean(load_raw(csv_path))
    counts_by_m = {
        m: compute_split_counts(clean_df, m, cfg) for m in cfg.window_candidates
    }

    markdown = build_markdown(counts_by_m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    print(build_table(counts_by_m))

    mismatches = find_mismatches(counts_by_m)
    if mismatches:
        for message in mismatches:
            print(f"MISMATCH: {message}", file=sys.stderr)
    else:
        print(
            "m=5 check: train 2,157 / validation 240 / test 599 windows (as expected)"
        )

    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
