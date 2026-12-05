"""Screen Loop and Hyde Park stations with the proposal's rules 1-5.

Run from the repo root:  python .github/scripts/select_stations.py
Demand statistics use June-August only. September and October are used only to
check that a station still exists and has not moved.
Writes data/processed/station_screen.csv and missing_ids_by_area.csv.
"""

import numpy as np
import pandas as pd

from divvy_data import OUT_DIR, day_type, hourly_counts, load_trips

AREAS = {  # lat min, lat max, lng min, lng max
    "Loop": (41.875, 41.900, -87.645, -87.600),
    "Hyde Park": (41.780, 41.810, -87.610, -87.575),
}
MOVE_LIMIT_M = 50  # results are identical for any limit from 10 to 200 m


def area_of(lat, lng):
    result = pd.Series("Other", index=lat.index)
    for area, (lat0, lat1, lng0, lng1) in AREAS.items():
        result[lat.between(lat0, lat1) & lng.between(lng0, lng1)] = area
    return result


def station_meta(trips):
    """Name, location and largest month-to-month shift for each station."""
    known = trips.dropna(subset=["start_station_id"])
    monthly = known.groupby(["start_station_id", "file_month"])[["start_lat", "start_lng"]].median()
    g = monthly.groupby("start_station_id")
    meta = g.median().rename(columns={"start_lat": "lat", "start_lng": "lng"})
    meta["months_present"] = g.size()
    span = g.max() - g.min()
    metres = 111_320
    meta["moved_m"] = (
        metres * np.hypot(span["start_lat"], span["start_lng"] * np.cos(np.radians(41.85)))
    ).round()
    meta["name"] = known.groupby("start_station_id")["start_station_name"].agg(lambda s: s.mode().iloc[0])
    meta["area"] = area_of(meta["lat"], meta["lng"])
    return meta


def screen(trips, meta):
    stations = meta.index[meta["area"] != "Other"]
    h = hourly_counts(trips, stations, "2026-06-01", "2026-09-01")
    h["day_type"], h["hour"] = day_type(h["ts"]), h["ts"].dt.hour
    h["total"] = h["D"] + h["R"]
    # Rule 5: departures in the hour after an event vs typical for that hour.
    h["typical"] = h.groupby(["station", "hour", "day_type"])["D"].transform("mean")
    h["next_D"] = h.groupby("station")["D"].shift(-1)
    h["next_typical"] = h.groupby("station")["typical"].shift(-1)
    g = h.groupby("station")
    out = pd.DataFrame({"dep": g["D"].sum(), "ret": g["R"].sum()})
    for k in (5, 4, 3):
        out[f"ev{k}"] = h[h["net"] >= k].groupby("station").size().reindex(out.index, fill_value=0)
    ev = h[h["net"] >= 5].groupby("station")
    out["next_hr_ratio"] = (ev["next_D"].sum() / ev["next_typical"].sum()).round(2)
    weekday = h[h["day_type"] == "weekday"]
    for label, lo, hi in (("am_dir", 6, 10), ("pm_dir", 15, 19)):
        peak = weekday[(weekday["hour"] >= lo) & (weekday["hour"] < hi)].groupby("station")
        out[label] = (peak["net"].sum() / peak["total"].sum()).round(2)
    rate = h.groupby(["station", "day_type"])["total"].mean().unstack()
    out["wkend_ratio"] = (rate["weekend"] / rate["weekday"]).round(2)
    summer = trips["started_at"].between("2026-06-01", "2026-09-01", inclusive="left")
    casual = trips[summer].groupby("start_station_id")["member_casual"].agg(lambda s: (s == "casual").mean())
    out["casual_share"] = casual.reindex(out.index).round(2)
    daily = h.assign(date=h["ts"].dt.date).groupby(["station", "date"])[["D", "R"]].sum()
    out["dep_days"] = (daily["D"] > 0).groupby("station").sum()
    out["ret_days"] = (daily["R"] > 0).groupby("station").sum()
    out = meta.join(out, how="inner")
    out["r1"] = (out["months_present"] == 5) & (out["moved_m"] <= MOVE_LIMIT_M)
    out["r2"] = (out["dep_days"] == 92) & (out["ret_days"] == 92)
    out["r3"] = out["ev5"] >= 50
    return out.rename_axis("station").sort_values(["area", "ev5"], ascending=[True, False])


def missing_ids(trips):
    """Share of rides without a station ID. Their coordinates are rounded to about
    1 km, so area is approximate. They cannot be matched back to a station."""
    parts = []
    for side in ("start", "end"):
        area = area_of(trips[f"{side}_lat"], trips[f"{side}_lng"]).rename("area")
        share = trips[f"{side}_station_id"].isna().groupby([area, trips["file_month"]]).mean()
        parts.append(share.round(3).rename(f"share_no_{side}_id"))
    return pd.concat(parts, axis=1)


def main():
    trips = load_trips()
    result = screen(trips, station_meta(trips))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(OUT_DIR / "station_screen.csv")
    missing = missing_ids(trips)
    missing.to_csv(OUT_DIR / "missing_ids_by_area.csv")
    ok = result[result["r1"] & result["r2"] & result["r3"]]
    print("\nStations passing rules 1-3:", ok.groupby("area").size().to_dict())
    cols = ["name", "ev5", "next_hr_ratio", "am_dir", "pm_dir", "wkend_ratio", "casual_share"]
    for area, rows in ok.groupby("area"):
        print(f"\n{area}\n{rows[cols].head(15).to_string()}")
    print(f"\n{missing.to_string()}")


if __name__ == "__main__":
    main()
