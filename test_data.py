"""Three small checks on the prepared windows and scalers."""

import numpy as np
import pytest

import config
import data

@pytest.fixture(scope="module")
def prepared():
    return data.prepare(config.CSV, config.M)

def test_split_is_ordered_and_has_no_overlap(prepared):
    train, val, test = (prepared[name]["idx"] for name in ("train", "val", "test"))
    assert train[-1] < val[0] <= val[-1] < test[0]
    everything = np.concatenate([train, val, test])
    assert np.array_equal(everything, np.arange(everything[0], everything[-1] + 1))

def test_window_target_is_the_next_day_price(prepared):
    for name in ("train", "val", "test"):
        part = prepared[name]
        assert np.array_equal(part["y"], prepared["price"][part["idx"] + 1])

def test_scaler_statistics_come_from_train_only(prepared):
    train = prepared["train"]
    rows = train["x"].reshape(-1, len(config.FEATURES))
    scaler = prepared["scaler"]
    assert np.array_equal(scaler["x"].data_min_, rows.min(axis=0))
    assert np.array_equal(scaler["x"].data_max_, rows.max(axis=0))
    assert scaler["y"].data_min_[0] == train["y"].min()
    assert scaler["y"].data_max_[0] == train["y"].max()
