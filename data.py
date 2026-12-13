"""Read the CSV, build features and cut scaled train/validation/test windows."""

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.preprocessing import MinMaxScaler

import config

NUMBERS = ["Price", "Open", "High", "Low"]

def load(path):
    """Return the cleaned frame: dates ascending, numbers as floats, volume in millions."""
    df = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
    df["Date"] = pd.to_datetime(df["Date"], format="%m/%d/%Y")
    df = df.sort_values("Date", kind="mergesort").reset_index(drop=True)
    for name in NUMBERS:
        df[name] = df[name].str.strip().str.replace(",", "", regex=False).astype(float)
    df["Change %"] = df["Change %"].str.strip().str.removesuffix("%").astype(float)

    volume = df["Vol."].str.strip()
    volume = volume.where(volume != "")                  # blanks become NaN
    ending = volume.str[-1].str.upper()
    suffix = ending.isin(("K", "M", "B"))
    number = pd.to_numeric(volume.where(~suffix, volume.str[:-1]), errors="raise")
    factor = pd.Series(1.0, index=volume.index).mask(ending == "K", 1e-3).mask(ending == "B", 1e3)
    df["Vol."] = (number * factor).ffill()               # previous day only, never the future
    df["Medium"] = (df["High"] + df["Low"]) / 2
    return df

def matrix(df):
    """Feature matrix in config order, one row per trading day."""
    return np.column_stack([df[name].to_numpy(dtype=np.float64) for name in config.FEATURES])

def scale_x(scaler, x):
    x = np.asarray(x, dtype=np.float64)
    return scaler["x"].transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)

def scale_y(scaler, y):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if scaler["delta_std"] is not None:
        return y / scaler["delta_std"]
    return scaler["y"].transform(y.reshape(-1, 1)).reshape(-1)

def unscale_y(scaler, y):
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    if scaler["delta_std"] is not None:
        return y * scaler["delta_std"]
    return scaler["y"].inverse_transform(y.reshape(-1, 1)).reshape(-1)

def scale_price(scaler, price):
    """Prices on the train price scale; delta metrics need this too."""
    price = np.asarray(price, dtype=np.float64).reshape(-1)
    return scaler["y"].transform(price.reshape(-1, 1)).reshape(-1)

def prepare(csv=config.CSV, m=config.M, delta=False, scale_all=False):
    """Return scaled windows plus the fitted scalers in a plain dict."""
    df = load(csv)
    price = df["Price"].to_numpy(dtype=np.float64)
    x = matrix(df)[:-1]                  # the last row has no next-day target
    y = price[1:]                        # y[t] is the close of day t + 1

    windows = np.ascontiguousarray(sliding_window_view(x, m, axis=0).transpose(0, 2, 1))
    yw = y[m - 1:]
    idx = np.arange(m - 1, len(x), dtype=np.intp)
    end = int(round(len(idx) * config.TRAIN_FRAC))
    cut = end - int(round(end * config.VAL_FRAC))
    positions = {"train": np.arange(0, cut, dtype=np.intp),
                 "val": np.arange(cut, end, dtype=np.intp),
                 "test": np.arange(end, len(idx), dtype=np.intp)}

    change = y - price[:-1]              # Price[t + 1] - Price[t]
    fit_x = x if scale_all else windows[positions["train"]]
    fit_y = y if scale_all else yw[positions["train"]]
    x_scaler = MinMaxScaler().fit(fit_x.reshape(-1, fit_x.shape[-1]))
    y_scaler = MinMaxScaler().fit(fit_y.reshape(-1, 1))
    delta_std = float(np.std(change[idx[positions["train"]]])) if delta else None
    scaler = {"x": x_scaler, "y": y_scaler, "delta_std": delta_std}

    result = {"scaler": scaler, "price": price, "idx": idx}
    for name, pos in positions.items():
        target_idx = idx[pos]
        result[name] = {"x": windows[pos], "y": yw[pos], "idx": target_idx,
                        "dates": df["Date"].iloc[target_idx + 1].to_numpy(),
                        "last_close": price[target_idx],
                        "x_scaled": scale_x(scaler, windows[pos]),
                        "y_scaled": scale_y(scaler, change[target_idx] if delta else yw[pos])}
    return result
