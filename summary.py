"""Print mean +/- std of price MAE and RMSE per model and window."""

import argparse
import json
from pathlib import Path

import numpy as np

def mean_std(values):
    """Mean and sample standard deviation, matching the docs tables (ddof=1)."""
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), (float(values.std(ddof=1)) if values.size > 1 else 0.0)

def main():
    parser = argparse.ArgumentParser(description="Summarise saved run metrics.")
    parser.add_argument("--results", default="results")
    parser.add_argument("--split", choices=("val", "test"), default="val")
    args = parser.parse_args()
    root, filename = Path(args.results), ("val_metrics.json" if args.split == "val" else "test_final.json")
    paths = list(root.glob(f"*_m*_s*/{filename}")) + list(root.glob(f"bonus/*_m*_s*/{filename}"))

    groups = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        groups.setdefault((payload["model"], int(payload["m"])), []).append(payload["metrics"]["price"])

    print(f"{args.split}: mean +/- std over seeds (price scale)")
    print(f"{'model':<16} {'m':>3} {'n':>2}  {'MAE':>22}  {'RMSE':>22}")
    for (model_name, m), rows in sorted(groups.items()):
        mae = mean_std([row["MAE"] for row in rows])
        rmse = mean_std([row["RMSE"] for row in rows])
        print(f"{model_name:<16} {m:>3} {len(rows):>2}  {mae[0]:>12,.1f} +/- {mae[1]:>7,.1f}  "
              f"{rmse[0]:>12,.1f} +/- {rmse[1]:>7,.1f}")

if __name__ == "__main__":
    main()
