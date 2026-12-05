"""Shared loading and cleaning for the Divvy net-outflow project (pandas).

Put the five monthly CSVs in data/Raw data/, then run from the repo root, in order:
  python .github/scripts/select_stations.py   station screen (rules 1-3)
  python .github/scripts/build_hourly.py      hourly.parquet, trips_clean.parquet, stations.parquet
  python .github/scripts/plot_rule5.py        rule 5 plots (needs build_hourly.py first)
Every output goes to data/processed/, which git ignores.
"""

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "Raw data"
OUT_DIR = ROOT / "data" / "processed"
MONTHS = ["202606", "202607", "202608", "202609", "202610"]
START, END = pd.Timestamp("2026-06-01"), pd.Timestamp("2026-11-01")  # END is exclusive

# Locked after running select_stations.py: one station per area and role.
STATIONS = pd.DataFrame(
    [
        ("CHI00253", "Loop", "Commuter", "Daley Center Plaza"),
        ("CHI00374", "Loop", "Leisure", "DuSable Lake Shore Dr & Monroe St"),
        ("CHI02327", "Loop", "Balanced", "Dearborn St & Erie St"),
        ("CHI00551", "Hyde Park", "Commuter", "University Ave & 57th St"),
        ("CHI00574", "Hyde Park", "Leisure", "Griffin Museum of Science and Industry"),
        ("CHI00583", "Hyde Park", "Balanced", "Ellis Ave & 55th St"),
    ],
    columns=["station", "area", "role", "station_name"],
)
HOLIDAYS = pd.to_datetime(["2026-07-03", "2026-09-07"])  # counted as weekend


def load_trips(raw_dir=RAW_DIR):
    """Read the five raw files and apply the proposal's cleaning steps 1 and 2."""
    frames = []
    for month in MONTHS:
        path = Path(raw_dir) / f"{month}-divvy-tripdata.csv"
        if not path.exists():
            raise SystemExit(f"Missing {path}. See data/README.md.")
        # ride_id is hex text in June-September but all digits in October,
        # so without dtype the monthly columns would have different types.
        df = pd.read_csv(path, dtype={"ride_id": "string"}, parse_dates=["started_at", "ended_at"])
        df["file_month"] = month
        frames.append(df)
    trips = pd.concat(frames, ignore_index=True)

    # June has 495 starts and 443 ends with ID " CHI02331" (leading space).
    for col in ["start_station_id", "end_station_id", "start_station_name", "end_station_name"]:
        trips[col] = trips[col].str.strip()

    steps = [("raw rows", len(trips))]
    trips = trips.drop_duplicates("ride_id")
    steps.append(("after dropping duplicate ride_id", len(trips)))
    in_window = trips["started_at"].between(START, END, inclusive="left") | trips["ended_at"].between(
        START, END, inclusive="left"
    )
    trips = trips[in_window]
    steps.append(("after keeping rides that start or end Jun 1 - Oct 31", len(trips)))
    duration = trips["ended_at"] - trips["started_at"]
    trips = trips[(duration >= pd.Timedelta(0)) & (duration <= pd.Timedelta(hours=24))]
    steps.append(("after dropping negative or >24 h rides", len(trips)))
    for label, n in steps:
        print(f"{n:>10,}  {label}")
    return trips.reset_index(drop=True)


def hourly_counts(trips, station_ids, start, end):
    """Station x hour grid with D, R and net; hours with no trips are 0."""
    dep = trips.groupby(["start_station_id", trips["started_at"].dt.floor("h")]).size()
    ret = trips.groupby(["end_station_id", trips["ended_at"].dt.floor("h")]).size()
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    grid = pd.MultiIndex.from_product([station_ids, hours], names=["station", "ts"])
    dep.index.names = ret.index.names = ["station", "ts"]
    hourly = pd.DataFrame(
        {"D": dep.reindex(grid, fill_value=0), "R": ret.reindex(grid, fill_value=0)}
    ).reset_index()
    hourly["net"] = hourly["D"] - hourly["R"]
    return hourly


def day_type(ts):
    weekend = (ts.dt.dayofweek >= 5) | ts.dt.normalize().isin(HOLIDAYS)
    return weekend.map({True: "weekend", False: "weekday"})
