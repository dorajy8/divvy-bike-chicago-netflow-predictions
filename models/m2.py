"""M2: independent Gamma-Poisson (Bayesian baseline).

For every group (station, hour of day, day type), departures D and returns R each get their own
Poisson rate with a Gamma prior. The prior mean is the station x block x day type training average,
worth n0 hours of data. The posterior is Gamma in closed form, and the posterior predictive for one
hour is negative binomial. P(net outflow >= 5) is the share of Monte Carlo draws (rate, then D and R)
with D - R >= 5. D and R are independent given their rates, and earlier hours of the same day are ignored.

Run from the repo root:
  python models/m2.py           fit on June-August, tune n0 on September, write September predictions
  python models/m2.py --final   refit the September pick on June-September, write October predictions
  python models/m2.py --checks  posterior predictive checks and credible intervals (training data only)

Predictions go to data/processed/preds/<split>/preds_m2_<protocol>.csv (station, ts, p, y).
M2 gives the same forecast under both protocols, so the file is written once per protocol name.
Score them with models/evaluate.py.

simulate_event_prob() and draw_rates() are shared with M3: M3 passes a day level multiplier theta.
M2 is the theta = 1 case.
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import skellam

from evaluate import GROUP, PEAK_HOURS, PREDS, PROCESSED, attach, brier, delta_brier, load_hourly, score_cuts

THRESHOLD = 5          # event: net outflow of at least this many bikes
N_DRAWS = 4000         # Monte Carlo draws per group
N0_GRID = [1, 5, 20]   # prior weight, in hours of data
N0_DEFAULT = 5
RATE_FLOOR = 0.01      # keeps a prior mean of exactly 0 from giving a degenerate Gamma
SEED = 7
PRIOR_GROUP = ["station", "block", "day_type"]
PROTOCOLS = ["start_of_day", "hour_ahead"]
CHOICE = PROCESSED / "m2_choice.json"
RATES = PROCESSED / "m2_rates.csv"
PPC = PROCESSED / "m2_ppc.csv"
INTERVALS = PROCESSED / "m2_credible_intervals.csv"


def fit_posterior(fit, n0):
    """Gamma posterior for the D and R rates of every group, one row per group.

    Columns a_D, b_D, a_R, b_R are the posterior shape and rate; lamD and lamR are the posterior means.
    """
    g = fit.groupby(GROUP).agg(block=("block", "first"), n=("D", "size"),
                               D_sum=("D", "sum"), R_sum=("R", "sum")).reset_index()
    prior = fit.groupby(PRIOR_GROUP)[["D", "R"]].mean().clip(lower=RATE_FLOOR)
    prior = prior.rename(columns={"D": "mD", "R": "mR"}).reset_index()
    g = g.merge(prior, on=PRIOR_GROUP, validate="m:1").set_index(GROUP)
    for k in ("D", "R"):
        g[f"a_{k}"] = n0 * g[f"m{k}"] + g[f"{k}_sum"]   # prior shape n0 * m plus observed count
        g[f"b_{k}"] = n0 + g["n"]                        # prior rate n0 plus observed hours
        g[f"lam{k}"] = g[f"a_{k}"] / g[f"b_{k}"]
    return g


def draw_rates(post, n_draws=N_DRAWS, rng=None):
    """Posterior draws of the D and R rates, arrays of shape (groups, n_draws)."""
    rng = rng or np.random.default_rng(SEED)
    size = (len(post), n_draws)
    lam = {k: rng.gamma(post[f"a_{k}"].to_numpy()[:, None], 1 / post[f"b_{k}"].to_numpy()[:, None], size=size)
           for k in ("D", "R")}
    return lam["D"], lam["R"]


def simulate_event_prob(lamD, lamR, theta=1.0, rng=None, threshold=THRESHOLD):
    """P(D - R >= threshold) from rate draws, averaged over the last axis.

    lamD and lamR hold posterior draws of the rates. theta is a multiplier on both rates
    (1 for M2; for M3, draws of the day level busyness, scalar or the same shape as lamD).
    """
    rng = rng or np.random.default_rng(SEED)
    D = rng.poisson(lamD * theta)
    R = rng.poisson(lamR * theta)
    return (D - R >= threshold).mean(axis=-1)


def predict(fit, rows, n0):
    """Event probability for each row in `rows`, from a model fit on `fit`."""
    post = fit_posterior(fit, n0)
    lamD, lamR = draw_rates(post)
    p_group = pd.Series(simulate_event_prob(lamD, lamR), index=post.index, name="p")
    p = rows.join(p_group, on=GROUP)["p"].to_numpy()
    if np.isnan(p).any():
        raise ValueError("Some rows belong to a group with no training hours")
    return p


def write_preds(rows, p, split):
    out = PREDS / split
    out.mkdir(parents=True, exist_ok=True)
    frame = rows[["station", "ts"]].assign(p=p, y=rows["y"].to_numpy())
    paths = []
    for protocol in PROTOCOLS:
        path = out / f"preds_m2_{protocol}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def chosen_n0():
    return json.loads(CHOICE.read_text())["n0"] if CHOICE.exists() else N0_DEFAULT


def tune(hourly):
    train, val = hourly[hourly["split"] == "train"], hourly[hourly["split"] == "val"]
    preds = {n0: predict(train, val, n0) for n0 in N0_GRID}
    base = val[["date", "y"]].assign(**{f"p_{n0}": p for n0, p in preds.items()})

    # Keep the default unless another n0 beats it with a paired interval that excludes 0.
    rows, better = [], []
    for n0 in N0_GRID:
        d, lo, hi = (0.0, 0.0, 0.0) if n0 == N0_DEFAULT else delta_brier(base, f"p_{n0}", f"p_{N0_DEFAULT}")
        rows.append({"n0": n0, "brier": round(brier(preds[n0], val["y"].to_numpy()), 4),
                     f"diff_vs_{N0_DEFAULT}": d, "lo": lo, "hi": hi})
        if n0 != N0_DEFAULT and hi < 0:
            better.append(n0)
    table = pd.DataFrame(rows)
    print("September Brier by prior weight (lower is better; diff is paired, 95% interval):")
    print(table.to_string(index=False))
    n0 = min(better, key=lambda k: table.loc[table["n0"] == k, "brier"].item()) if better else N0_DEFAULT

    df = attach(val[["station", "ts", "y"]].assign(p=preds[n0]), hourly, "val")
    print(f"\nM2 with n0 = {n0} on September:")
    print(score_cuts(df).to_string())
    d, lo, hi = delta_brier(df, "p", "p_clim")
    print(f"\nBrier(M2) - Brier(climatology): {d} (95% interval {lo} to {hi})")

    CHOICE.write_text(json.dumps({"n0": n0}))
    # Posterior mean rates fit on June-August, for M3's estimate of k.
    fit_posterior(train, n0)[["lamD", "lamR"]].reset_index().to_csv(RATES, index=False)
    paths = write_preds(val, df["p"].to_numpy(), "val")
    print(f"\nPicked n0 = {n0}. Saved {CHOICE.name}, {RATES.name} and {paths[0].parent}/preds_m2_*.csv.")


def final(hourly):
    """Refit the September pick on June-September and predict October. Prints no October scores."""
    if not CHOICE.exists():
        raise SystemExit("Run python models/m2.py first to pick n0 on September.")
    n0 = chosen_n0()
    fit_rows = hourly[hourly["split"].isin(["train", "val"])]
    test = hourly[hourly["split"] == "test"]
    paths = write_preds(test, predict(fit_rows, test, n0), "test")
    print(f"Refit n0 = {n0} on June-September. Saved {paths[0].parent}/preds_m2_*.csv ({len(test):,} rows).")


def checks(hourly):
    """Posterior predictive checks and credible intervals, on training data only."""
    n0 = chosen_n0()
    train = hourly[hourly["split"] == "train"]
    post = fit_posterior(train, n0)
    rng = np.random.default_rng(SEED)
    lamD, lamR = draw_rates(post, rng=rng)
    net = rng.poisson(lamD) - rng.poisson(lamR)   # one simulated hour per draw

    sim = pd.DataFrame({"sim_event_rate": (net >= THRESHOLD).mean(axis=1), "sim_var_net": net.var(axis=1, ddof=1)},
                       index=post.index)
    obs = train.groupby(GROUP).agg(obs_event_rate=("y", "mean"), obs_var_net=("net", "var"))
    stations = pd.read_parquet(PROCESSED / "stations.parquet")[["station", "area", "role"]]
    ppc = obs.join(sim).reset_index().merge(stations, on="station")
    ppc["peak"] = ppc["hour"].isin(PEAK_HOURS)
    ppc.to_csv(PPC, index=False)

    cols = ["obs_event_rate", "sim_event_rate", "obs_var_net", "sim_var_net"]
    print(f"Posterior predictive check on June-August, n0 = {n0}. Group means (station x hour x day type):")
    print(ppc.groupby(["role", "peak"])[cols].mean().round(3).to_string())
    print("\nIf M2 misses shared busyness, sim_var_net falls below obs_var_net, most at commuter stations in peak hours.")

    # Credible intervals: each rate draw implies an exact event probability (Skellam), so the
    # spread of those probabilities is the posterior uncertainty about P(event).
    roles = stations.set_index("station")["role"]
    commuter = ppc[(ppc["role"] == "Commuter") & (ppc["day_type"] == "weekday")].nlargest(1, "obs_event_rate").iloc[0]
    leisure = ppc[(ppc["role"] == "Leisure") & (ppc["day_type"] == "weekend") & (ppc["hour"] == 15)]
    leisure = leisure.nlargest(1, "obs_event_rate").iloc[0]
    out = []
    for label, row in (("commuter weekday peak", commuter), ("leisure weekend afternoon", leisure)):
        key = (row["station"], row["hour"], row["day_type"])
        i = post.index.get_loc(key)
        p_draws = skellam.sf(THRESHOLD - 1, lamD[i], lamR[i])   # P(D - R >= THRESHOLD) per draw
        out.append({"case": label, "station": key[0], "role": roles[key[0]], "hour": key[1], "day_type": key[2],
                    "post_mean": p_draws.mean(), "ci90_lo": np.percentile(p_draws, 5),
                    "ci90_hi": np.percentile(p_draws, 95), "train_event_rate": row["obs_event_rate"]})
    intervals = pd.DataFrame(out)
    intervals.to_csv(INTERVALS, index=False)
    print("\nPosterior mean of P(event) with 90% credible interval:")
    print(intervals.round(3).to_string(index=False))
    print(f"\nSaved {PPC.name} and {INTERVALS.name}.")


def main():
    hourly = load_hourly().sort_values(["station", "ts"]).reset_index(drop=True)
    if "--final" in sys.argv:
        final(hourly)
    elif "--checks" in sys.argv:
        checks(hourly)
    else:
        tune(hourly)


if __name__ == "__main__":
    main()
