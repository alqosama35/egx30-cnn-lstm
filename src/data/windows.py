"""Supervised windows and a chronological train/validation/test split (WP04).

A sample for target row ``t`` is the input block ``X[t-m+1 : t+1]`` (shape
``(m, F)``) paired with ``y[t]``. Windows are never shuffled, and no window
uses a row later than its own target day. Samples whose history is shorter
than ``m`` rows (the first ``m - 1`` rows) are dropped.

The split is decided by the *target* index of each window, not by the first
row of the window: a window whose inputs reach back into an earlier split is
still legitimate history. The split is applied to the window samples, so the
shares are the configured 72% / 8% / 20% of ``N_w`` (within rounding).

TensorFlow is intentionally not imported here; this module depends only on
numpy.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def make_windows(
    X: np.ndarray, y: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build ``(Xw, yw, idx)`` for look-back ``m``.

    For every target row ``t`` in ``m - 1 .. N - 1`` the sample input is
    ``X[t - m + 1 : t + 1]`` and the target is ``y[t]``. Returned shapes are
    ``Xw``: ``(N - m + 1, m, F)``, ``yw``: ``(N - m + 1,)`` and ``idx``:
    ``(N - m + 1,)`` holding the target row indices. No window contains a row
    after its own target ``t``.
    """
    X = np.asarray(X)
    y = np.asarray(y)

    if X.ndim != 2:
        raise ValueError(f"X must be 2-D (N, F); got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1-D (N,); got shape {y.shape}")
    if len(X) != len(y):
        raise ValueError(f"X and y length mismatch: {len(X)} != {len(y)}")
    if not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError(f"m must be a positive integer; got {m!r}")
    if len(X) < m:
        raise ValueError(f"Need at least m={m} rows to build one window; got {len(X)}")

    # sliding_window_view appends the window axis at the end: (N-m+1, F, m);
    # moving it before the feature axis gives the required (N-m+1, m, F).
    windows = sliding_window_view(X, m, axis=0).transpose(0, 2, 1)
    Xw = np.ascontiguousarray(windows)

    # Copy so later mutation of the inputs cannot leak into the samples.
    yw = np.array(y[m - 1 :], copy=True)
    idx = np.arange(m - 1, len(X), dtype=np.intp)

    return Xw, yw, idx


def split_indices(
    n: int, train_frac: float, val_frac_of_train: float
) -> dict[str, np.ndarray]:
    """Return contiguous ``train``/``val``/``test`` positions over ``range(n)``.

    The first ``round(n * train_frac)`` positions form the train+validation
    region; the rest is test. Inside that region the last
    ``round(region_size * val_frac_of_train)`` positions are validation and the
    remainder is train. The three arrays are ordered, disjoint and cover
    ``range(n)`` exactly. A ``ValueError`` is raised when the fractions are
    invalid or leave a split empty (``n`` too small).
    """
    if not isinstance(n, (int, np.integer)) or n <= 0:
        raise ValueError(f"n must be a positive integer; got {n!r}")
    if not 0.0 < train_frac < 1.0:
        raise ValueError(f"train_frac must be in (0, 1); got {train_frac!r}")
    if not 0.0 < val_frac_of_train < 1.0:
        raise ValueError(
            f"val_frac_of_train must be in (0, 1); got {val_frac_of_train!r}"
        )

    n = int(n)
    region_end = int(round(n * train_frac))
    n_val = int(round(region_end * val_frac_of_train))

    train = np.arange(0, region_end - n_val, dtype=np.intp)
    val = np.arange(region_end - n_val, region_end, dtype=np.intp)
    test = np.arange(region_end, n, dtype=np.intp)

    if len(train) == 0 or len(val) == 0 or len(test) == 0:
        raise ValueError(
            f"n={n} is too small for train_frac={train_frac} and "
            f"val_frac_of_train={val_frac_of_train}: "
            f"train={len(train)}, val={len(val)}, test={len(test)}"
        )

    return {"train": train, "val": val, "test": test}


def chronological_split(
    Xw: np.ndarray,
    yw: np.ndarray,
    idx: np.ndarray,
    dates_of_targets: Any,
    cfg: Any,
) -> dict[str, Any]:
    """Split window samples chronologically by their target index.

    ``split_indices`` is applied to the ``N_w`` window samples. Each returned
    split therefore holds ``Xw``, ``yw``, the target ``dates`` and ``idx``.
    Boundary dates (first/last target date per split) and sample counts are
    returned under ``"boundaries"`` and ``"counts"``.

    ``dates_of_targets`` may be either the ``N_w`` target dates already aligned
    with the window samples, or the per-row dates of length ``N`` (as returned
    by :func:`src.data.features.build_features`); in the latter case the dates
    are selected with ``idx``.
    """
    Xw = np.asarray(Xw)
    yw = np.asarray(yw)
    idx = np.asarray(idx)
    dates = np.asarray(dates_of_targets)

    if len(dates) != len(idx):
        # Treat the input as per-row dates and align them to the target rows.
        if len(idx) == 0 or len(dates) <= int(idx.max()):
            raise ValueError(
                "dates_of_targets must either match the number of windows "
                f"({len(idx)}) or contain every target index (max {idx.max()} for "
                f"{len(dates)} dates)"
            )
        dates = dates[idx]

    if not (len(Xw) == len(yw) == len(idx) == len(dates)):
        raise ValueError(
            "Xw, yw, idx and dates_of_targets must have the same length; got "
            f"{len(Xw)}, {len(yw)}, {len(idx)}, {len(dates)}"
        )

    positions = split_indices(len(idx), cfg.train_frac, cfg.val_frac_of_train)

    result: dict[str, Any] = {}
    boundaries: dict[str, tuple[Any, Any]] = {}
    counts: dict[str, int] = {}

    for name in ("train", "val", "test"):
        pos = positions[name]
        result[name] = {
            "Xw": Xw[pos],
            "yw": yw[pos],
            "dates": dates[pos],
            "idx": idx[pos],
        }
        boundaries[name] = (dates[pos[0]], dates[pos[-1]])
        counts[name] = int(len(pos))

    result["boundaries"] = boundaries
    result["counts"] = counts

    return result
