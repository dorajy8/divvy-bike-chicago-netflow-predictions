"""Build the cleaned data files every model reads.

Run from the repo root:  python .github/scripts/build_hourly.py
Writes to data/processed/ (git-ignored):
  hourly.parquet       modeling table, 6 stations x 153 days x 24 hours
  trips_clean.parquet  cleaned trips, all stations
  stations.parquet     the six locked stations with area, role and name
"""

import pandas as pd

from divvy_data import END, OUT_DIR, START, STATIONS, day_type, hourly_counts, load_trips


def build_hourly(trips):
    h = hourly_counts(trips, STATIONS["station"], START, END)
    h["date"], h["hour"] = h["ts"].dt.normalize(), h["ts"].dt.hour
    h["block"] = pd.cut(
        h["hour"], [0, 6, 10, 15, 19, 24], right=False,
        labels=["overnight", "morning", "midday", "evening_peak", "night"],
    ).astype(str)
    h["day_type"] = day_type(h["ts"])
    h["y"] = (h["net"] >= 5).astype(int)
    h["split"] = h["ts"].dt.month.map({6: "train", 7: "train", 8: "train", 9: "val", 10: "test"})

    # Features use earlier hours only. The first hours of June 1 have no history
    # in the raw files, so those lags stay missing.
    by_station = h.groupby("station")
    for col in ("D", "R", "net"):
        h[f"{col}_lag1"] = by_station[col].shift(1)
    by_day = h.groupby(["station", "date"])
    for col in ("D", "R"):
        h[f"{col}_sofar"] = by_day[col].cumsum() - h[col]
    h["net_lastweek"] = by_station["net"].shift(24 * 7)
    for col in ("D_lag1", "R_lag1", "net_lag1", "net_lastweek"):
        h[col] = h[col].astype("Int64")

    order = ["station", "ts", "date", "hour", "block", "day_type", "D", "R", "net", "y", "split",
             "D_lag1", "R_lag1", "net_lag1", "D_sofar", "R_sofar", "net_lastweek"]
    h = h[order].sort_values(["station", "ts"]).reset_index(drop=True)
    assert len(h) == 6 * 153 * 24
    assert not h.duplicated(["station", "ts"]).any()
    return h


def main():
    trips = load_trips()
    hourly = build_hourly(trips)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    trips.to_parquet(OUT_DIR / "trips_clean.parquet", index=False)
    STATIONS.to_parquet(OUT_DIR / "stations.parquet", index=False)
    hourly.to_parquet(OUT_DIR / "hourly.parquet", index=False)
    summary = hourly.merge(STATIONS, on="station").groupby(["area", "role", "station_name", "split"])["y"]
    print(f"\n{len(hourly):,} rows in hourly.parquet. Event hours (net >= 5):")
    # October is the test set: only show train and validation.
    print(summary.sum().unstack()[["train", "val"]].to_string())


if __name__ == "__main__":
    main()
