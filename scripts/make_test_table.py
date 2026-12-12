"""Build the final test-metric tables from saved JSON artifacts (R31).

The script reads numbers from files only; no metric is typed in by hand. It
writes ``docs/tables/test_table.md`` with

* Table A, the primary **price-scale** comparison, and
* Table B, the secondary **scaled-scale** comparison, carrying a warning that
  scaled values are not comparable across different scalings.

The corrected protocol uses window ``m = 21`` for the CNN-LSTM and the LSTM
baseline: it was chosen on validation as the lowest mean validation RMSE of the
CNN-LSTM over seeds 0-4.  Rows come from

* ``results/persistence_test.json`` (single deterministic forecast, written by
  the first test run; its windows are ``m = 21`` for the protocol),
* ``results/cnn_lstm_m21_s*/test_final.json`` (CNN-LSTM, seeds 0-4),
* ``results/baseline_m21_s*/test_final.json`` (LSTM baseline, seeds 0-4), and
* ``results/bonus/cnn_lstm_delta_m5_s*/test_final.json`` (bonus variant, the
  pre-registered ``m = 5``, seeds 0-2).

The original seeds 0-2 comparison at ``m = 5`` is kept only when
``results/cnn_lstm_m5_s*/test_final.json`` exists.  The corrected run kept the
``m = 5`` folders for validation only, so in the current tree that comparison
is not available: the superseded ``m = 5`` test runs live in
``results_superseded_buggy/`` and are deliberately never read.

The script never trains, never evaluates the test set and never writes into
``results/``.

Usage::

    .venv/bin/python scripts/make_test_table.py
    .venv/bin/python scripts/make_test_table.py --out /tmp/test_table.md
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]

METRICS: tuple[str, ...] = ("MAE", "MSE", "RMSE")
SCALES: tuple[str, ...] = ("price", "scaled")

#: Protocol window for the CNN-LSTM and the LSTM baseline (chosen on validation).
PROTOCOL_M = 21
#: Pre-registered window of the bonus variant.
BONUS_M = 5
#: Window of the original runs kept only for the bonus comparison.
LEGACY_M = 5

ORIGINAL_MODEL = "cnn_lstm"
BASELINE_MODEL = "baseline"
VARIANT_MODEL = "cnn_lstm_delta"
BONUS_SEEDS: tuple[int, ...] = (0, 1, 2)

DEFAULT_OUT = Path("docs/tables/test_table.md")


@dataclass(frozen=True)
class Arm:
    """One table row: a label plus per-seed metric dictionaries."""

    label: str
    results: dict[int, dict[str, float]]
    single: bool = False

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(sorted(self.results))

    @property
    def display_label(self) -> str:
        """Return the table label, annotated with seed count unless single."""
        if self.single:
            return self.label
        return describe_arm(self.label, self.seeds)


def compute_stats(values: Iterable[float]) -> tuple[float, float]:
    """Return ``(mean, sample std with ddof=1)`` for ``values``.

    A single value has no spread, so its standard deviation is reported as
    zero rather than ``nan``.
    """
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError("cannot summarise an empty sequence")
    mean = float(array.mean())
    std = float(array.std(ddof=1)) if array.size > 1 else 0.0
    return mean, std


def describe_arm(label: str, seeds: Sequence[int]) -> str:
    """Return ``label`` annotated with the seed span and sample size."""
    seeds = tuple(seeds)
    if not seeds:
        return label
    span = f"{seeds[0]}-{seeds[-1]}" if len(seeds) > 1 else f"{seeds[0]}"
    return f"{label} (seeds {span}, n={len(seeds)})"


def load_metrics(path: Path, scale: str = "price") -> dict[str, float]:
    """Read ``metrics.<scale>`` (MAE, MSE, RMSE) from a ``test_final.json``."""
    if scale not in SCALES:
        raise ValueError(f"unknown scale {scale!r}; expected one of {SCALES}")

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    values = payload["metrics"][scale]
    return {metric: float(values[metric]) for metric in METRICS}


def load_persistence(path: Path) -> dict[str, float]:
    """Read the top-level persistence metrics (they have no seed or scale)."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {metric: float(payload[metric]) for metric in METRICS}


def discover_runs(root: Path, model: str, m: int) -> dict[int, Path]:
    """Return ``seed -> test_final.json`` for every run that exists under root."""
    runs: dict[int, Path] = {}
    pattern = f"{model}_m{m}_s*/test_final.json"
    for path in Path(root).glob(pattern):
        seed = int(path.parent.name.rsplit("_s", 1)[1])
        runs[seed] = path
    return dict(sorted(runs.items()))


def resolve_protocol_m(results_dir: Path) -> int:
    """Return the protocol window, falling back for legacy/synthetic layouts.

    The corrected tree has ``m = 21`` test runs, so that is returned.  A toy
    tree that only has ``m = 5`` runs (as in the offline tests) returns 5; this
    keeps the helper usable without silently reading a missing window.
    """
    for candidate in (PROTOCOL_M, LEGACY_M, 42):
        if discover_runs(results_dir, ORIGINAL_MODEL, candidate):
            return candidate
    return PROTOCOL_M


def collect_arm(label: str, run_paths: dict[int, Path], scale: str) -> Arm:
    """Load every run in ``run_paths`` into one arm for the requested scale."""
    if not run_paths:
        raise FileNotFoundError(f"no runs found for arm {label!r}")
    return Arm(
        label=label,
        results={
            seed: load_metrics(path, scale)
            for seed, path in sorted(run_paths.items())
        },
    )


def _legacy_label(protocol_m: int) -> str:
    """Label of the m = 5 original runs kept for the bonus comparison."""
    if protocol_m == LEGACY_M:
        return (
            "CNN-LSTM original, level target, m = 5 "
            "-- bonus comparison arm (superseded m = 5 test runs)"
        )
    return (
        "CNN-LSTM original, level target, m = 5 "
        "-- original seeds 0-2 comparison (superseded m = 5 test runs)"
    )


def build_arms(
    results_dir: Path,
    bonus_dir: Path,
    persistence_path: Path,
    scale: str,
    m: int | None = None,
) -> list[Arm]:
    """Build the table rows in display order for one scale.

    Persistence is a price-only reference: it has no scaled-scale metric and is
    therefore omitted from the scaled table.  The m = 5 original comparison is
    included only when those test files exist under ``results/``.
    """
    protocol_m = resolve_protocol_m(results_dir) if m is None else m
    original = discover_runs(results_dir, ORIGINAL_MODEL, protocol_m)
    baseline = discover_runs(results_dir, BASELINE_MODEL, protocol_m)
    variant = discover_runs(bonus_dir, VARIANT_MODEL, BONUS_M)
    legacy = discover_runs(results_dir, ORIGINAL_MODEL, LEGACY_M)
    legacy_original = {
        seed: path for seed, path in legacy.items() if seed in BONUS_SEEDS
    }

    arms: list[Arm] = []
    if scale == "price":
        arms.append(
            Arm(
                label="Persistence (tomorrow = today)",
                results={0: load_persistence(persistence_path)},
                single=True,
            )
        )

    arms.append(
        collect_arm(
            f"CNN-LSTM original, level target, m = {protocol_m}",
            original,
            scale,
        )
    )
    if legacy_original:
        arms.append(
            collect_arm(_legacy_label(protocol_m), legacy_original, scale)
        )
    arms.extend(
        [
            collect_arm(
                f"LSTM baseline, m = {protocol_m}",
                baseline,
                scale,
            ),
            collect_arm(
                "CNN-LSTM bonus variant, change target, m = 5",
                variant,
                scale,
            ),
        ]
    )
    return arms


def _format_number(value: float, scale: str) -> str:
    """Format one number: thousands + 1 decimal for price, 4 decimals scaled."""
    if scale == "price":
        return f"{value:,.1f}"
    return f"{value:,.4f}"


def _format_cell(arm: Arm, metric: str, scale: str) -> str:
    """Format one cell: mean ± sample std, or a single value for persistence."""
    if arm.single:
        return _format_number(arm.results[0][metric], scale)
    mean, std = compute_stats(row[metric] for row in arm.results.values())
    return f"{_format_number(mean, scale)} ± {_format_number(std, scale)}"


def render_table(arms: list[Arm], scale: str) -> str:
    """Render one Markdown table for the given scale."""
    lines = [
        "| Arm | MAE | MSE | RMSE |",
        "|---|---:|---:|---:|",
    ]
    for arm in arms:
        cells = " | ".join(_format_cell(arm, metric, scale) for metric in METRICS)
        lines.append(f"| {arm.display_label} | {cells} |")
    return "\n".join(lines)


def _legacy_note(protocol_m: int, legacy_m5_available: bool) -> str:
    """Explain the status of the m = 5 original test runs."""
    if protocol_m == LEGACY_M:
        return (
            "The original CNN-LSTM rows on seeds 0-2 reuse the same m = 5 runs "
            "as the seeds 0-4 row and are labelled as the **bonus comparison "
            "arm**, the arm `docs/BONUS.md` compares the change-target variant "
            "against. These m = 5 test runs are the superseded runs and are "
            "shown only for that comparison."
        )
    if legacy_m5_available:
        return (
            "The original seeds 0-2 comparison at m = 5 uses "
            "`results/cnn_lstm_m5_s{0,1,2}`. Those m = 5 test runs were "
            "superseded by the corrected protocol runs and are shown only "
            "because they still exist under `results/`; the row is labelled "
            "accordingly."
        )
    return (
        "The original seeds 0-2 comparison at m = 5 is **not available**: the "
        "corrected `results/cnn_lstm_m5_s*` folders contain validation "
        "artifacts only (no `test_final.json`). The superseded m = 5 test runs "
        "in `results_superseded_buggy/` are deliberately not used, so that row "
        "is dropped."
    )


def render_markdown(
    price_arms: list[Arm],
    scaled_arms: list[Arm],
    *,
    protocol_m: int = PROTOCOL_M,
    legacy_m5_available: bool = False,
) -> str:
    """Render the complete document with both tables and the references."""
    return (
        f"# Test metrics (EGX 30, one-step-ahead, m = {protocol_m})\n\n"
        "Every value is read from a saved JSON file by "
        "`scripts/make_test_table.py`; no number is typed in by hand. Rows with "
        "more than one seed report the mean ± the sample standard deviation "
        "(`ddof = 1`) across the seeds shown. Persistence is a single "
        "deterministic forecast: it comes from `results/persistence_test.json`, "
        f"which was written by the first test run, and its windows are "
        f"`m = {protocol_m}` for the protocol.\n\n"
        f"The CNN-LSTM and LSTM-baseline protocol arms use `m = {protocol_m}`. "
        "That window was chosen on validation: it has the lowest mean "
        "validation RMSE over seeds 0-4 for the CNN-LSTM "
        "(see `docs/tables/validation_grid.md`).\n\n"
        "## Table A: price scale (primary)\n\n"
        "Price-scale errors are in EGX 30 points and are directly comparable "
        "across arms.\n\n"
        f"{render_table(price_arms, 'price')}\n\n"
        f"{_legacy_note(protocol_m, legacy_m5_available)}\n\n"
        "## Table B: scaled scale (secondary)\n\n"
        "> **Warning:** scaled-scale errors are **NOT comparable across "
        "different scalings**: the MinMax range itself differs, so a smaller "
        "scaled number can be a measurement artefact rather than a smaller "
        "price error (see `docs/RESULTS.md`). The bonus variant's scaled "
        "metrics apply the **level-price** scaler to the reconstructed price, "
        "as recorded in `docs/BONUS.md`.\n\n"
        f"{render_table(scaled_arms, 'scaled')}\n\n"
        "Persistence is a price-only reference and has no scaled-scale metric, "
        "so it is omitted from Table B.\n\n"
        "## Training curves\n\n"
        "`loss.png` (training and validation loss per epoch) is stored next to "
        "each run's other artifacts:\n\n"
        f"- CNN-LSTM protocol, seeds 0-4: "
        f"`results/cnn_lstm_m{protocol_m}_s{{0,1,2,3,4}}/loss.png`\n"
        f"- LSTM baseline protocol, seeds 0-4: "
        f"`results/baseline_m{protocol_m}_s{{0,1,2,3,4}}/loss.png`\n"
        "- CNN-LSTM bonus variant, seeds 0-2: "
        "`results/bonus/cnn_lstm_delta_m5_s{0,1,2}/loss.png`\n"
    )


def build_parser() -> argparse.ArgumentParser:
    """Return the argument parser for the test-table script."""
    parser = argparse.ArgumentParser(
        prog="python scripts/make_test_table.py",
        description="Write the price- and scaled-scale test tables from JSON.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="root results directory (default: <repo>/results)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help=f"Markdown output path (default: {DEFAULT_OUT})",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Build both tables, print them, write the Markdown and return 0."""
    args = build_parser().parse_args(argv)

    results_dir = (
        Path(args.results_dir)
        if args.results_dir is not None
        else _REPO_ROOT / "results"
    )
    bonus_dir = results_dir / "bonus"
    persistence_path = results_dir / "persistence_test.json"
    out_path = Path(args.out) if args.out is not None else _REPO_ROOT / DEFAULT_OUT

    protocol_m = resolve_protocol_m(results_dir)
    legacy_original = {
        seed: path
        for seed, path in discover_runs(results_dir, ORIGINAL_MODEL, LEGACY_M).items()
        if seed in BONUS_SEEDS
    }

    price_arms = build_arms(
        results_dir, bonus_dir, persistence_path, "price", m=protocol_m
    )
    scaled_arms = build_arms(
        results_dir, bonus_dir, persistence_path, "scaled", m=protocol_m
    )

    markdown = render_markdown(
        price_arms,
        scaled_arms,
        protocol_m=protocol_m,
        legacy_m5_available=bool(legacy_original),
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(markdown, encoding="utf-8")

    print(render_table(price_arms, "price"))
    print()
    print(render_table(scaled_arms, "scaled"))
    print(f"\nProtocol window: m = {protocol_m}")
    print(f"m = 5 original comparison available: {bool(legacy_original)}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised via ``main``
    raise SystemExit(main())
