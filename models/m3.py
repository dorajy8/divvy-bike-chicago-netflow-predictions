"""M3: shared rate Gamma-Poisson (dependence and time series).

M3 is M2 plus one idea: a station day busyness multiplier theta, with mean 1 and variance 1/k, that
multiplies both the departure and the return rate for every hour of that day. Because D and R share
theta, they move together on busy and quiet days.

  start of day:  theta ~ Gamma(k, k)                                   (the prior; nothing about today)
  hour ahead:    theta | earlier hours ~ Gamma(k + observed so far, k + expected so far)

"Observed so far" is the day's departures plus returns before the hour; "expected so far" is the sum of
M2's posterior mean rates (lamD + lamR) over the same hours. k comes from the training days: the spread
of the daily ratio observed / expected, after subtracting its Poisson noise (see estimate_k).
M2 is the case theta = 1 (k = infinity). The rates, the draws and the Monte Carlo step are M2's.

Run from the repo root (run models/m2.py first; M3 reads its n0 choice):
  python models/m3.py                 fit on June-August, estimate k, write September predictions
  python models/m3.py --final         refit on June-September, write October predictions
  python models/m3.py --diagnostics   r by date, the daily ratio by station, and the D and R correlation

Predictions go to data/processed/preds/<split>/preds_m3_<protocol>.csv (station, ts, p, y).
Score them with models/evaluate.py.
"""

import json
import sys

import numpy as np
import pandas as pd

from evaluate import GROUP, PEAK_HOURS, PREDS, PROCESSED, attach, delta_brier, load_hourly, score_cuts
from m2 import N_DRAWS, SEED, chosen_n0, draw_rates, fit_posterior, predict as predict_m2, simulate_event_prob

K_FILE = PROCESSED / "m3_k.json"
DAILY = PROCESSED / "m3_daily_ratio.csv"
PLOT = PROCESSED / "m3_r_by_date.png"
CHUNK = 500   # rows per batch in the hour ahead simulation, to keep memory small


def estimate_k(fit, post):
    """Spread of the shared daily multiplier, from the training days.

    For each station day, r = observed trips / trips M2 expected. Part of the scatter in r is Poisson
    noise of size about 1/E, so v = mean((r - 1)^2) - mean(1 / E) and k = 1 / v.
    If v <= 0 there is no shared daily effect: k is infinite and M3 equals M2.
    """
    lam = (post["lamD"] + post["lamR"]).rename("lam")
    d = fit.join(lam, on=GROUP).assign(trips=lambda x: x["D"] + x["R"])
    day = d.groupby(["station", "date"]).agg(O=("trips", "sum"), E=("lam", "sum")).reset_index()
    day["r"] = day["O"] / day["E"]
    v = ((day["r"] - 1) ** 2).mean() - (1 / day["E"]).mean()
    return (1 / v if v > 0 else float("inf")), v, day


def predict_start_of_day(post, rows, k, n_draws=N_DRAWS, seed=SEED):
    """theta is drawn from its prior Gamma(k, k); the forecast is the same for every day in a group."""
    rng = np.random.default_rng(seed)
    lamD, lamR = draw_rates(post, n_draws, rng)
    theta = rng.gamma(k, 1 / k, size=lamD.shape) if np.isfinite(k) else 1.0
    p_group = pd.Series(simulate_event_prob(lamD, lamR, theta, rng), index=post.index, name="p")
    return rows.join(p_group, on=GROUP)["p"].to_numpy()


def predict_hour_ahead(post, rows, k, n_draws=N_DRAWS, seed=SEED):
    """theta is updated with the day's earlier hours. rows must be sorted by station and ts."""
    rng = np.random.default_rng(seed)
    lamD, lamR = draw_rates(post, n_draws, rng)
    g = post.index.get_indexer(pd.MultiIndex.from_frame(rows[GROUP]))
    if (g < 0).any():
        raise ValueError("Some rows belong to a group with no training hours")

    # Expected trips in the hours before this one, on the same station day.
    mean_trips = (post["lamD"] + post["lamR"]).to_numpy()[g]
    running = rows.assign(m=mean_trips).groupby(["station", "date"])["m"].cumsum().to_numpy()
    exp_sofar = running - mean_trips
    obs_sofar = (rows["D_sofar"] + rows["R_sofar"]).to_numpy(dtype=float)

    p = np.empty(len(rows))
    for s in range(0, len(rows), CHUNK):
        sl = slice(s, s + CHUNK)
        if np.isfinite(k):
            shape = (k + obs_sofar[sl])[:, None]
            rate = (k + exp_sofar[sl])[:, None]
            theta = rng.gamma(shape, 1 / rate, size=(len(shape), n_draws))
        else:
            theta = 1.0
        p[sl] = simulate_event_prob(lamD[g[sl]], lamR[g[sl]], theta, rng)
    return p


def write_preds(rows, p_sod, p_ha, split):
    out = PREDS / split
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for protocol, p in (("start_of_day", p_sod), ("hour_ahead", p_ha)):
        path = out / f"preds_m3_{protocol}.csv"
        rows[["station", "ts"]].assign(p=p, y=rows["y"].to_numpy()).to_csv(path, index=False)
        paths.append(path)
    return paths


def save_k(split, k, v, n0):
    saved = json.loads(K_FILE.read_text()) if K_FILE.exists() else {}
    saved[split] = {"k": None if not np.isfinite(k) else round(float(k), 3), "v": round(float(v), 5), "n0": n0}
    K_FILE.write_text(json.dumps(saved, indent=1))


def fit_split(hourly, fit_splits, predict_split):
    n0 = chosen_n0()
    fit = hourly[hourly["split"].isin(fit_splits)]
    rows = hourly[hourly["split"] == predict_split]
    post = fit_posterior(fit, n0)
    k, v, _ = estimate_k(fit, post)
    p_sod = predict_start_of_day(post, rows, k)
    p_ha = predict_hour_ahead(post, rows, k)
    return n0, fit, rows, k, v, p_sod, p_ha


def tune(hourly):
    n0, fit, val, k, v, p_sod, p_ha = fit_split(hourly, ["train"], "val")
    print(f"Prior weight n0 = {n0} (from M2). v = {v:.4f}, k = {k:.1f}" if np.isfinite(k)
          else f"v = {v:.4f} <= 0: no shared daily effect, so M3 equals M2 (k infinite).")
    if np.isfinite(k):
        print(f"A typical station day is about {100 / np.sqrt(k):.0f}% busier or quieter than M2 expects.")

    p_m2 = predict_m2(fit, val, n0)
    frame = val[["station", "ts", "y"]].assign(p=p_ha, p_sod=p_sod, p_m2=p_m2)
    m1_path = PREDS / "val" / "preds_m1_hour_ahead.csv"
    if m1_path.exists():
        m1 = pd.read_csv(m1_path, parse_dates=["ts"])[["station", "ts", "p"]].rename(columns={"p": "p_m1"})
        frame = frame.merge(m1, on=["station", "ts"], how="left", validate="1:1")
    df = attach(frame, hourly, "val")

    for label, col in (("M3 start of day", "p_sod"), ("M3 hour ahead", "p"), ("M2 (same forecast either way)", "p_m2")):
        print(f"\n{label} on September:")
        print(score_cuts(df, col).to_string())
    print("\nPaired Brier differences, negative means the first is better (95% interval):")
    pairs = [("M3 start of day", "p_sod", "M2", "p_m2"), ("M3 hour ahead", "p", "M3 start of day", "p_sod"),
             ("M3 hour ahead", "p", "M2", "p_m2")]
    if "p_m1" in df and df["p_m1"].notna().all():
        pairs.append(("M3 hour ahead", "p", "M1", "p_m1"))
    for a, ca, b, cb in pairs:
        d, lo, hi = delta_brier(df, ca, cb)
        print(f"  {a} minus {b}: {d} ({lo} to {hi})")

    save_k("val", k, v, n0)
    paths = write_preds(val, p_sod, p_ha, "val")
    print(f"\nSaved {K_FILE.name} and {paths[0].parent}/preds_m3_*.csv.")


def final(hourly):
    """Refit on June-September and predict October. Prints no October scores."""
    n0, fit, test, k, v, p_sod, p_ha = fit_split(hourly, ["train", "val"], "test")
    save_k("test", k, v, n0)
    paths = write_preds(test, p_sod, p_ha, "test")
    print(f"Refit on June-September: n0 = {n0}, k = {k:.1f}. Saved {paths[0].parent}/preds_m3_*.csv ({len(test):,} rows).")


def diagnostics(hourly):
    """The latent daily rate from raw counts: r by date, its spread by station, and the D and R correlation."""
    n0 = chosen_n0()
    train = hourly[hourly["split"] == "train"]
    post = fit_posterior(train, n0)
    k, v, day = estimate_k(train, post)
    day.to_csv(DAILY, index=False)
    stations = pd.read_parquet(PROCESSED / "stations.parquet")[["station", "area", "role"]]

    print(f"All stations: v = {v:.4f}, k = {k:.1f}\n")
    by_station = day.groupby("station")["r"].agg(mean_r="mean", sd_r="std").reset_index().merge(stations, on="station")
    print("Daily ratio r = observed / expected trips, by station (June-August):")
    print(by_station[["station", "area", "role", "mean_r", "sd_r"]].round(3).to_string(index=False))

    corr = train.groupby(GROUP)[["D", "R"]].apply(lambda g: g["D"].corr(g["R"])).rename("corr_DR").reset_index()
    corr = corr.merge(stations, on="station").assign(peak=lambda x: x["hour"].isin(PEAK_HOURS))
    print("\nWithin group hourly correlation of D and R (mean over station x hour x day type groups):")
    print(corr.groupby(["role", "peak"])["corr_DR"].mean().round(3).to_string())
    print("\nA clearly positive correlation is the pattern a shared daily rate produces; zero is what M2 assumes.")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\nmatplotlib is not installed, so the r by date plot was skipped.")
        return
    fig, axes = plt.subplots(3, 2, figsize=(11, 8), sharex=True, sharey=True)
    for ax, (s, g) in zip(axes.T.ravel(), day.groupby("station")):
        g = g.sort_values("date")
        ax.plot(g["date"], g["r"], lw=0.8, color="0.6")
        ax.plot(g["date"], g["r"].rolling(7, center=True).mean(), lw=1.8, color="#800000")
        ax.axhline(1, color="k", lw=0.5)
        ax.set_title(f"{s} ({stations.set_index('station').loc[s, 'role']})", fontsize=9)
    fig.suptitle("Observed / expected trips per day, June-August (red: 7 day average)")
    fig.tight_layout()
    fig.savefig(PLOT, dpi=130)
    print(f"\nSaved {DAILY.name} and {PLOT.name}.")


def main():
    hourly = load_hourly().sort_values(["station", "ts"]).reset_index(drop=True)
    if "--final" in sys.argv:
        final(hourly)
    elif "--diagnostics" in sys.argv:
        diagnostics(hourly)
    else:
        tune(hourly)


if __name__ == "__main__":
    main()
