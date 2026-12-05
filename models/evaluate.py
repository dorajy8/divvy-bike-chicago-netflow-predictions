"""Score prediction files with the metrics in the methodology doc.

Every model writes data/processed/preds/<split>/preds_<model>_<protocol>.csv
with columns station, ts, p, y. This script scores every file in that folder.

Run from the repo root:  python models/evaluate.py val
Only run it on test after every model is tuned on September.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
PREDS = PROCESSED / "preds"
GROUP = ["station", "hour", "day_type"]
PEAK_HOURS = list(range(6, 10)) + list(range(15, 19))  # morning and evening_peak blocks
TRAIN_MONTHS = {"val": ["train"], "test": ["train", "val"]}  # data each split's models were fit on


def load_hourly():
    hourly = pd.read_parquet(PROCESSED / "hourly.parquet")
    stations = pd.read_parquet(PROCESSED / "stations.parquet")
    return hourly.merge(stations[["station", "area"]], on="station")


def climatology(hourly, split):
    """Training event frequency per station x hour x day type."""
    fit = hourly[hourly["split"].isin(TRAIN_MONTHS[split])]
    return fit.groupby(GROUP)["y"].mean().rename("p_clim")


def attach(preds, hourly, split):
    """Add group columns and the climatology forecast to a prediction file."""
    preds = preds.assign(ts=pd.to_datetime(preds["ts"]))
    cols = ["station", "ts", "date", "hour", "day_type", "area", "y"]
    out = preds.merge(hourly[cols], on=["station", "ts"], suffixes=("", "_true"), validate="1:1")
    if not (out["y"] == out["y_true"]).all():
        raise ValueError("y in the prediction file does not match hourly.parquet")
    out = out.join(climatology(hourly, split), on=GROUP)
    expected = (hourly["split"] == split).sum()
    if len(out) != expected:
        raise ValueError(f"{len(out)} predictions, expected {expected} for {split}")
    return out.drop(columns="y_true")


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def log_loss(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def scores(df, col="p"):
    b, bc = brier(df[col], df["y"]), brier(df["p_clim"], df["y"])
    return {"hours": len(df), "event_rate": round(df["y"].mean(), 3), "brier": round(b, 4),
            "brier_clim": round(bc, 4), "skill": round(1 - b / bc, 3),
            "log_loss": round(log_loss(df[col], df["y"]), 4)}


def score_cuts(df, col="p"):
    """Overall, by area, and peak hours only."""
    rows = {"overall": scores(df, col)}
    for area, g in df.groupby("area"):
        rows[area] = scores(g, col)
    rows["peak hours"] = scores(df[df["hour"].isin(PEAK_HOURS)], col)
    return pd.DataFrame(rows).T


def reliability(df, col="p", bins=8):
    """Observed event rate vs mean forecast in quantile bins of the forecast."""
    b = pd.qcut(df[col].rank(method="first"), bins, labels=False)
    return df.groupby(b).agg(mean_p=(col, "mean"), observed=("y", "mean"), hours=("y", "size")).round(3)


def delta_brier(df, col_a, col_b, n_boot=2000, seed=7):
    """Brier(a) - Brier(b) with a 95% paired bootstrap interval over days.
    Negative means a is better."""
    d = df.assign(a=(df[col_a] - df["y"]) ** 2, b=(df[col_b] - df["y"]) ** 2)
    daily = d.groupby("date")[["a", "b"]].agg(["sum", "size"])
    sa, sb, n = daily[("a", "sum")].to_numpy(), daily[("b", "sum")].to_numpy(), daily[("a", "size")].to_numpy()
    idx = np.random.default_rng(seed).integers(0, len(n), (n_boot, len(n)))
    boot = (sa[idx].sum(1) - sb[idx].sum(1)) / n[idx].sum(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return round((sa.sum() - sb.sum()) / n.sum(), 5), round(lo, 5), round(hi, 5)


def main():
    split = sys.argv[1] if len(sys.argv) > 1 else "val"
    if split not in TRAIN_MONTHS:
        raise SystemExit("Usage: python models/evaluate.py [val|test]")
    files = sorted((PREDS / split).glob("preds_*.csv"))
    if not files:
        raise SystemExit(f"No prediction files in {PREDS / split}")
    hourly = load_hourly()
    for f in files:
        df = attach(pd.read_csv(f), hourly, split)
        print(f"\n=== {f.stem} ({split}) ===")
        print(score_cuts(df).to_string())
        d, lo, hi = delta_brier(df, "p", "p_clim")
        print(f"\nBrier(model) - Brier(climatology): {d} (95% interval {lo} to {hi})")
        print(f"\nReliability (8 quantile bins of p):\n{reliability(df).to_string()}")


if __name__ == "__main__":
    main()
