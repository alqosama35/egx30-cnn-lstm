"""Offline tests for the bonus mechanism helpers.

Only the pure correlation/sign-agreement helpers are exercised, on hand-made
arrays. No saved weights, no CSV, no TensorFlow and no writes are involved.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "analyse_bonus_mechanism.py"


def _load_mechanism_module():
    """Load the diagnostic script without requiring ``scripts`` to be a package."""
    spec = importlib.util.spec_from_file_location(
        "analyse_bonus_mechanism", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


mechanism = _load_mechanism_module()


def test_perfect_agreement_has_correlation_one_and_full_sign_match() -> None:
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([1.0, 2.0, 3.0, 4.0])

    metrics = mechanism.change_metrics(predicted, actual)

    assert metrics["correlation"] == pytest.approx(1.0)
    assert metrics["sign_agreement"] == pytest.approx(1.0)


def test_opposite_signs_have_correlation_minus_one_and_no_sign_match() -> None:
    actual = np.array([-2.0, -1.0, 1.0, 2.0])
    predicted = np.array([2.0, 1.0, -1.0, -2.0])

    metrics = mechanism.change_metrics(predicted, actual)

    assert metrics["correlation"] == pytest.approx(-1.0)
    # Every predicted sign is the opposite of the actual sign.
    assert metrics["sign_agreement"] == pytest.approx(0.0)


def test_hand_made_mixed_case_reports_signed_and_absolute_means() -> None:
    actual = np.array([2.0, -1.0, -3.0, -4.0])
    predicted = np.array([1.0, -2.0, 3.0, -4.0])

    metrics = mechanism.change_metrics(predicted, actual)

    assert metrics["mean_abs_predicted_change"] == pytest.approx(2.5)
    assert metrics["mean_abs_actual_change"] == pytest.approx(2.5)
    assert metrics["mean_predicted_change"] == pytest.approx(-0.5)
    # Signs: +/+, -/-, +/- and -/- -> three of four days match.
    assert metrics["sign_agreement"] == pytest.approx(0.75)
    assert metrics["correlation"] == pytest.approx(0.3241763593892431)


def test_constant_prediction_raises_for_undefined_correlation() -> None:
    actual = np.array([1.0, 2.0, 3.0, 4.0])
    predicted = np.array([-1.0, -1.0, -1.0, -1.0])

    with pytest.raises(ValueError, match="constant"):
        mechanism.change_metrics(predicted, actual)
