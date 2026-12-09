"""Bayesian hierarchical negative-binomial regression for hourly departures and returns (PyMC).

Why this model: M1 gets most of its edge from the day's running totals of departures and returns used
separately. A shared daily multiplier cannot express that, so here each direction gets its own regression
on what has happened so far today. The first fits showed that departures rise with returns so far and with
the net balance so far (bikes that came in can go out), and that a single dispersion for every station and
hour left the model overconfident at some stations (Dearborn) and in the morning. This version adds the
last hour's counts, which M1 also uses, and lets the dispersion differ by station and time of day.

For hour i at station s in time-of-day block b (D = departures, R = returns, o is either one):

    log mu_o[i] = log(lam_o[i]) + a[o, s] + sum over terms c of beta[o, c, s, b] * x_c[i]
    terms: same direction so far      x = log((o so far + 2) / (expected o so far + 2))
           opposite direction so far  x = the same ratio for the other outcome
           net balance so far         x = (excess of returns over departures so far) / sqrt(expected trips so far + 1)
           same direction last hour   x = log((o last hour + 1) / (expected o last hour + 1))
           opposite direction last hour, likewise for the other outcome
    outcome_o[i] ~ NegativeBinomial(mu_o[i], alpha[o, s, b])

lam_o is M2's posterior mean rate (so M2 is the model with every coefficient equal to 0) and "expected so far"
sums it over the earlier hours of the day. In the net balance, the excess is observed (R - D) minus expected
(lamR - lamD) so far, divided by the square root of the expected trips so far, so it is in standard-deviation
units and comparable across stations. Coefficients are partially pooled across stations:
beta[o, c, s, b] = m[o, c, b] + sigma[o, c] * z[o, c, s, b], with z ~ Normal(0, 1) (non-centered).
m is the average effect in a block and sigma says how much stations differ. The dispersion is partially pooled
the same way on the log scale: log alpha[o, s, b] = alpha_mu[o] + alpha_sd[o] * w[o, s, b] (alpha large means
plain Poisson). The event is a tail of D - R, so getting the dispersion right matters for the probability.

Priors: a ~ Normal(0, 0.3), m ~ Normal(0, 0.5), sigma ~ HalfNormal(0.5), alpha_mu ~ Normal(log 10, 1),
alpha_sd ~ HalfNormal(0.5).

The forecast for an hour is P(D - R >= 5) from posterior predictive draws: for each posterior draw, simulate
D and R from their negative binomials and count how often D - R >= 5. Only the hour-ahead protocol is
produced, as for M1: the running totals are inputs, and setting them to zero for a start-of-day forecast is
not meaningful because the terms are not centered at zero in the training data.

Run from the repo root (needs: pip install pymc):
  python models/glm.py           fit on June-August, score September, write September predictions
  python models/glm.py --final   refit on June-September, write October predictions (prints no scores)
Options:
  --level   multiply M2's rates (and the expected counts in every term) by the station level from hmm.py
  --fast    short sampling for debugging (2 chains x 300 draws)

Predictions go to data/processed/preds/<split>/preds_<tag>_hour_ahead.csv (tag glm or glm_level).
Run models/m2.py first: this model reads M2's rates and n0.
"""

import sys

import numpy as np
import pandas as pd

try:
    import arviz as az
    import pymc as pm
except ImportError:
    raise SystemExit("This model needs PyMC. Install it with: python -m pip install pymc")

from evaluate import GROUP, PREDS, PROCESSED, attach, delta_brier, load_hourly, score_cuts
from hmm import station_levels
from m2 import THRESHOLD, chosen_n0, fit_posterior

LEVEL = "--level" in sys.argv
FAST = "--fast" in sys.argv
TAG = "glm_level" if LEVEL else "glm"
DELTA = 0.95                 # station-level memory, the value the HMM picked on September
PSEUDO = 2.0                 # pseudo-count in the running-total ratios, log((observed + 2) / (expected + 2))
SEED = 7
DRAWS, TUNE, CHAINS = (300, 300, 2) if FAST else (1000, 1000, 4)
TERMS = ["same direction so far", "opposite direction so far", "net balance so far",
         "same direction last hour", "opposite direction last hour"]
N_TERMS = len(TERMS)
COEFS = PROCESSED / f"{TAG}_coefs.csv"


# ---- data ----------------------------------------------------------------------------------

def prepare(hourly, fit_splits, n0):
    """M2 rates (fit on fit_splits), the station level, and the running-total features for every hour."""
    post = fit_posterior(hourly[hourly["split"].isin(fit_splits)], n0)
    h = hourly.join(post[["lamD", "lamR"]], on=GROUP)
    s = pd.factorize(h["station"], sort=True)[0]
    b, blocks = pd.factorize(h["block"], sort=True)
    date = pd.to_datetime(h["date"])
    t = (date - date.min()).dt.days.to_numpy()

    tot = h.assign(o=h["D"] + h["R"], e=h["lamD"] + h["lamR"]).groupby([s, t])[["o", "e"]].sum()
    ell = (station_levels(tot["o"].unstack().to_numpy(float), tot["e"].unstack().to_numpy(float), DELTA)
           if LEVEL else np.ones((s.max() + 1, t.max() + 1)))
    lvl = ell[s, t]                                    # known before the day starts, from earlier days only

    def before_this_hour(x):                           # totals earlier the same day
        return pd.Series(x).groupby([s, t]).cumsum().to_numpy() - x

    def last_hour(x):                                  # previous hour at the same station (0 at a station's first hour)
        return pd.Series(x).groupby(s).shift(1).fillna(0.0).to_numpy()

    lamD, lamR = h["lamD"].to_numpy() * lvl, h["lamR"].to_numpy() * lvl
    D, R = h["D"].to_numpy(float), h["R"].to_numpy(float)
    D_so, R_so, ED_so, ER_so = (before_this_hour(x) for x in (D, R, lamD, lamR))
    xD = np.log((D_so + PSEUDO) / (ED_so + PSEUDO))
    xR = np.log((R_so + PSEUDO) / (ER_so + PSEUDO))
    xB = ((R_so - D_so) - (ER_so - ED_so)) / np.sqrt(ED_so + ER_so + 1.0)
    lD = np.log((last_hour(D) + 1.0) / (last_hour(lamD) + 1.0))
    lR = np.log((last_hour(R) + 1.0) / (last_hour(lamR) + 1.0))
    # Terms per outcome, in the order of TERMS.
    feats = [np.column_stack([xD, xR, xB, lD, lR]), np.column_stack([xR, xD, xB, lR, lD])]
    return dict(h=h, s=s, b=b, blocks=list(blocks), stations=sorted(h["station"].unique()),
                lam=[lamD, lamR], feats=feats, y=[h["D"].to_numpy(), h["R"].to_numpy()])


# ---- model ---------------------------------------------------------------------------------

def fit(d, fit_splits):
    mask = d["h"]["split"].isin(fit_splits).to_numpy()
    S, B = len(d["stations"]), len(d["blocks"])
    s, b = d["s"][mask], d["b"][mask]
    with pm.Model():
        a = pm.Normal("a", 0.0, 0.3, shape=(2, S))                          # outcome (D, R) x station
        m = pm.Normal("m", 0.0, 0.5, shape=(2, N_TERMS, B))                 # outcome x term x block
        sigma = pm.HalfNormal("sigma", 0.5, shape=(2, N_TERMS))
        z = pm.Normal("z", 0.0, 1.0, shape=(2, N_TERMS, S, B))
        beta = pm.Deterministic("beta", m[:, :, None, :] + sigma[:, :, None, None] * z)
        alpha_mu = pm.Normal("alpha_mu", np.log(10.0), 1.0, shape=2)
        alpha_sd = pm.HalfNormal("alpha_sd", 0.5, shape=2)
        w = pm.Normal("w", 0.0, 1.0, shape=(2, S, B))
        alpha = pm.Deterministic("alpha", pm.math.exp(alpha_mu[:, None, None] + alpha_sd[:, None, None] * w))
        for o in range(2):
            x = d["feats"][o][mask]
            eta = np.log(d["lam"][o][mask]) + a[o, s]
            for c in range(N_TERMS):
                eta = eta + beta[o, c, s, b] * x[:, c]
            pm.NegativeBinomial("y_" + "DR"[o], mu=pm.math.exp(eta), alpha=alpha[o, s, b], observed=d["y"][o][mask])
        return pm.sample(DRAWS, tune=TUNE, chains=CHAINS, target_accept=0.9, random_seed=SEED, progressbar=True)


def draws_of(idata, n_keep=1000):
    """Posterior draws as plain arrays, thinned to at most n_keep."""
    p = idata.posterior
    out = {k: np.asarray(p[k]).reshape((-1,) + np.asarray(p[k]).shape[2:]) for k in ("a", "beta", "alpha")}
    keep = np.linspace(0, len(out["a"]) - 1, min(n_keep, len(out["a"]))).astype(int)
    return {k: v[keep] for k, v in out.items()}


def forecast(d, draws, split, rng, reps=2, chunk=300):
    """P(D - R >= 5) for every hour in `split`, from posterior predictive draws."""
    a, beta, alpha = draws["a"], draws["beta"], draws["alpha"]
    rows = np.flatnonzero((d["h"]["split"] == split).to_numpy())
    p = np.empty(len(rows))
    for i in range(0, len(rows), chunk):
        sel = rows[i:i + chunk]
        s, b = d["s"][sel], d["b"][sel]
        counts = []
        for o in range(2):
            x = d["feats"][o][sel]
            eta = np.log(d["lam"][o][sel])[None, :] + a[:, o, s]
            for c in range(N_TERMS):
                eta = eta + beta[:, o, c, s, b] * x[:, c]
            mu, al = np.exp(eta), alpha[:, o, s, b]
            counts.append(rng.negative_binomial(al, al / (al + mu), size=(reps,) + mu.shape))
        p[i:i + chunk] = ((counts[0] - counts[1]) >= THRESHOLD).mean(axis=(0, 1))
    return p


# ---- reporting -----------------------------------------------------------------------------

def sampler_check(idata):
    summ = az.summary(idata, var_names=["a", "m", "sigma", "alpha_mu", "alpha_sd"])
    print(f"Sampler check: largest r_hat {summ['r_hat'].max():.3f} (want < 1.01), "
          f"smallest bulk ESS {summ['ess_bulk'].min():.0f} (want > 400).")


def report_fit(d, idata):
    sampler_check(idata)
    B, S = len(d["blocks"]), len(d["stations"])
    m = np.asarray(idata.posterior["m"]).reshape(-1, 2, N_TERMS, B)
    rows = []
    for o, oname in enumerate("DR"):
        for c, term in enumerate(TERMS):
            for k, block in enumerate(d["blocks"]):
                v = m[:, o, c, k]
                rows.append({"outcome": oname, "term": term, "block": block, "mean": v.mean(),
                             "lo90": np.percentile(v, 5), "hi90": np.percentile(v, 95)})
    coefs = pd.DataFrame(rows)
    coefs.to_csv(COEFS, index=False)
    print("\nAverage effect of each term by time of day (m, on the log-rate scale, 90% credible intervals).")
    print("For the ratio terms 1 means the rate scales one-for-one with observed / expected. For net balance it is")
    print("the change in log-rate per standard deviation of excess net inflow so far.")
    print(coefs.round(2).to_string(index=False))

    beta = np.asarray(idata.posterior["beta"]).reshape(-1, 2, N_TERMS, S, B)
    k = d["blocks"].index("evening_peak") if "evening_peak" in d["blocks"] else B - 1
    per = pd.DataFrame({"station": d["stations"]})
    for o, oname in enumerate("DR"):
        for c, term in enumerate(TERMS[:3]):
            per[f"{oname}: {term}"] = beta[:, o, c, :, k].mean(0)
    print(f"\nPer-station coefficients in the {d['blocks'][k]} block (posterior means, first three terms).")
    print(per.round(2).to_string(index=False))
    sig = np.asarray(idata.posterior["sigma"]).reshape(-1, 2, N_TERMS).mean(0)
    print("\nPosterior mean of sigma (how much stations differ), rows D and R:")
    print(pd.DataFrame(sig, index=["D", "R"], columns=TERMS).round(2).to_string())
    alpha = np.asarray(idata.posterior["alpha"]).reshape(-1, 2, S, B).mean(0)
    print("\nPosterior mean dispersion alpha by station (rows) and block (columns), departures then returns. Small values")
    print("mean heavy tails, large values mean close to Poisson:")
    for o, oname in enumerate("DR"):
        print(f"{oname}:")
        print(pd.DataFrame(alpha[o], index=d["stations"], columns=d["blocks"]).round(1).to_string())


def tune(hourly):
    n0 = chosen_n0()
    d = prepare(hourly, ["train"], n0)
    idata = fit(d, ["train"])
    report_fit(d, idata)
    rng = np.random.default_rng(SEED)
    val = d["h"][d["h"]["split"] == "val"]
    p = forecast(d, draws_of(idata), "val", rng)
    df = attach(val[["station", "ts", "y"]].assign(p=p), hourly, "val")
    print(f"\n{TAG}, hour_ahead, on September:")
    print(score_cuts(df).to_string())
    dd, lo, hi = delta_brier(df, "p", "p_clim")
    print(f"Brier({TAG}) - Brier(climatology): {dd} (95% interval {lo} to {hi})")
    for name, tag in [("M1", "m1"), ("M2", "m2"), ("final HMM", "hmm"), ("HMM without level", "hmm_nolevel")]:
        f = PREDS / "val" / f"preds_{tag}_hour_ahead.csv"
        if f.exists():                 # negative = this model is better
            other = pd.read_csv(f, parse_dates=["ts"])[["station", "ts", "p"]].rename(columns={"p": "p_other"})
            dd, lo, hi = delta_brier(df.merge(other, on=["station", "ts"], validate="1:1"), "p", "p_other")
            print(f"Brier({TAG}) - Brier({name}): {dd} (95% interval {lo} to {hi})")
    out = PREDS / "val"
    out.mkdir(parents=True, exist_ok=True)
    val[["station", "ts"]].assign(p=p, y=val["y"].to_numpy()).to_csv(out / f"preds_{TAG}_hour_ahead.csv", index=False)
    print(f"\nSaved {out}/preds_{TAG}_hour_ahead.csv and {COEFS.name}.")


def final(hourly):
    """Refit on June-September and predict October. Prints no October scores."""
    d = prepare(hourly, ["train", "val"], chosen_n0())
    idata = fit(d, ["train", "val"])
    sampler_check(idata)
    rng = np.random.default_rng(SEED)
    test = d["h"][d["h"]["split"] == "test"]
    p = forecast(d, draws_of(idata), "test", rng)
    out = PREDS / "test"
    out.mkdir(parents=True, exist_ok=True)
    test[["station", "ts"]].assign(p=p, y=test["y"].to_numpy()).to_csv(out / f"preds_{TAG}_hour_ahead.csv", index=False)
    print(f"Refit on June-September. Saved {out}/preds_{TAG}_hour_ahead.csv ({len(test):,} rows).")


def main():
    hourly = load_hourly().sort_values(["station", "ts"]).reset_index(drop=True)
    final(hourly) if "--final" in sys.argv else tune(hourly)


if __name__ == "__main__":
    main()
