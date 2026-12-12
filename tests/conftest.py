"""Shared pytest fixtures for the experiment tests.

The synthetic CSV mirrors the quirks of the real EGX 30 export: a UTF-8 BOM,
every field quoted, newest-first ``MM/DD/YYYY`` dates, thousands commas, volume
suffixed with ``M`` (including a few blanks) and percentages ending in ``%``.
Tests therefore never need the real dataset or a GPU.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import Config

HEADER = ("Date", "Price", "Open", "High", "Low", "Vol.", "Change %")


@pytest.fixture
def make_csv():
    """Return a factory that writes a synthetic raw CSV in the real format."""

    def _make(path: str | Path, n: int = 120) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        rng = np.random.default_rng(20240401)
        dates = pd.bdate_range(end="2024-12-31", periods=n)

        close = 10_000.0 + np.cumsum(rng.normal(0.0, 80.0, n))
        close = np.maximum(close, 1_000.0)
        open_ = close + rng.normal(0.0, 40.0, n)
        high = np.maximum(open_, close) + rng.uniform(10.0, 120.0, n)
        low = np.minimum(open_, close) - rng.uniform(10.0, 120.0, n)
        volume = rng.uniform(0.5, 50.0, n)

        change = np.zeros(n, dtype=np.float64)
        change[1:] = (close[1:] / close[:-1] - 1.0) * 100.0

        # Blank a few volumes, but never the earliest row: clean() forward-fills
        # from the previous day and would reject a missing first value.
        missing = set(
            rng.choice(np.arange(1, n), size=min(3, n - 1), replace=False).tolist()
        )

        rows = []
        # Newest-first row order, exactly like the source file.
        for i in range(n - 1, -1, -1):
            vol_text = "" if i in missing else f"{volume[i]:.2f}M"
            rows.append(
                (
                    dates[i].strftime("%m/%d/%Y"),
                    f"{close[i]:,.2f}",
                    f"{open_[i]:,.2f}",
                    f"{high[i]:,.2f}",
                    f"{low[i]:,.2f}",
                    vol_text,
                    f"{change[i]:.2f}%",
                )
            )

        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, quoting=csv.QUOTE_ALL)
            writer.writerow(HEADER)
            writer.writerows(rows)

        return path

    return _make


@pytest.fixture
def tiny_config() -> Config:
    """Return a fast configuration for smoke tests."""
    return Config(
        max_epochs=2,
        patience=1,
        batch_size=16,
        seeds=(0,),
        window_candidates=(5,),
    )
