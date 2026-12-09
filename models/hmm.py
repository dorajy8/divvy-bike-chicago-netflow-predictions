"""HMM: a hidden daily busyness state shared by departures and returns, on top of a station level.

Each station-day has a hidden state z in {1..K} that multiplies M2's rates, scaled by a station level l:

    D ~ Poisson(theta_z * l * lamD),  R ~ Poisson(theta_z * l * lamR)   (independent across hours given z)

States follow a Markov chain across days with transition matrix A, so a busy day makes the next day more
likely to be busy. lamD and lamR are M2's posterior mean rates (fit with theta = 1), so this is two-stage
empirical Bayes, as in the plan. Given z, a day's likelihood depends on the data only through
O = sum(D + R) and E = sum(l * (lamD + lamR)): log L_z = O * log(theta_z) - theta_z * E. Within a day the
same formula, with the totals up to the previous hour, gives the hour-ahead update.

Station level. Pooled states cannot follow a station whose traffic shifts for weeks (University Ave and Ellis
roughly double from mid-September), so each station has a level l carried across days. It is a discounted
Gamma-Poisson: before each day the posterior from the earlier days is down-weighted by delta, and the day's
observed and expected trips update it. It uses only earlier days, so it is causal. delta is tuned on
September together with K. Use --no-level to switch it off (l = 1).

theta and A are pooled across the six stations (each station is its own chain). The initial state
distribution is the stationary distribution of A. States are ordered by theta (state 0 = quietest).

Fitting: EM (Baum-Welch) first for a point estimate, then Gibbs sampling (forward-filtering backward-sampling
for the states, Gamma for theta, Dirichlet for each row of A). The forecasts average over the Gibbs draws, so
parameter uncertainty is carried into P(event).

Two forecast protocols. Both may use all earlier days (through the station level):
  start_of_day  nothing from the forecast day: the state is drawn from the stationary distribution
  hour_ahead    plus yesterday's filtered state pushed through A and the day's hours before h

Run from the repo root:
  python models/hmm.py           fit on June-August, tune on September, write September predictions
  python models/hmm.py --final   refit the September pick on June-September, write October predictions
  python models/hmm.py --checks  fitted parameters and posterior predictive check (training data only)
Options (each writes its own files, so the ablations sit next to the final model):
  --no-level   ablation without the station level
  --iid        ablation without memory across days (every row of A equals the state frequencies)
  --em         EM point estimate only (fast, for debugging)

A variant with separate multipliers for departures and returns was tried and removed: the fitted multipliers
were equal in every state and September Brier did not change, so day-level busyness moves both together.

Predictions go to data/processed/preds/<split>/preds_<tag>_<protocol>.csv (station, ts, p, y), where the tag is
hmm (final), hmm_nolevel or hmm_iid. Score them with models/evaluate.py.
Run models/m2.py first: this model reads M2's rates and n0.
"""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

from evaluate import GROUP, PEAK_HOURS, PREDS, PROCESSED, attach, brier, delta_brier, load_hourly, score_cuts
from m2 import N_DRAWS, SEED, THRESHOLD, chosen_n0, draw_rates, fit_posterior, simulate_event_prob

K_GRID = [2, 3]                       # number of hidden states
DELTA_GRID = [0.5, 0.8, 0.9, 0.95, 0.99]   # daily discount for the station level (memory about 1 / (1 - delta) days)
LEVEL_PRIOR = 1.0                     # starting weight of the level's Gamma prior, in expected trips
N_ITER, BURN, THIN = 600, 300, 3      # Gibbs sampler: 100 kept draws
THETA_PRIOR = (2.0, 2.0)              # Gamma(shape, rate) prior on every theta, mean 1
DIRICHLET = 1.0                       # Dirichlet prior weight on each transition probability
EM_PSEUDO = 1.0                       # pseudo-count on each transition in the EM M-step
PROTOCOLS = ["start_of_day", "hour_ahead"]
NO_LEVEL = "--no-level" in sys.argv
IID = "--iid" in sys.argv
TAG = "_".join(["hmm"] + [name for name, on in (("nolevel", NO_LEVEL), ("iid", IID)) if on])
CHOICE = PROCESSED / f"{TAG}_choice.json"
PARAMS = PROCESSED / f"{TAG}_params.json"
PPC = PROCESSED / f"{TAG}_ppc.csv"


# ---- Markov chain pieces -------------------------------------------------------------------

def stationary(A):
    """Stationary distribution of the transition matrix A (rows sum to 1)."""
    vals, vecs = np.linalg.eig(A.T)
    v = np.abs(np.real(vecs[:, np.argmin(np.abs(vals - 1))]))
    return v / v.sum()


def day_loglik(O, E, theta):
    """(n, T, K) log-likelihood of each day's totals under each state, constants dropped."""
    return O[..., None] * np.log(theta) - E[..., None] * theta


def filter_seqs(ll, A, pi0):
    """Forward filter over days for n sequences at once.

    ll: (n, T, K) log-likelihoods. Returns filtered state probabilities alpha (n, T, K),
    the rescaled likelihoods L, and the scale factors c needed by the backward pass.
    """
    n, T, K = ll.shape
    shift = ll.max(axis=2, keepdims=True)
    L = np.exp(ll - shift)
    alpha, c = np.empty((n, T, K)), np.empty((n, T))
    a = pi0 * L[:, 0]
    c[:, 0] = a.sum(1)
    alpha[:, 0] = a / c[:, :1]
    for t in range(1, T):
        a = (alpha[:, t - 1] @ A) * L[:, t]
        c[:, t] = a.sum(1)
        alpha[:, t] = a / c[:, t:t + 1]
    return alpha, L, c


def ffbs(alpha, A, rng):
    """Sample a state path for every sequence given the filtered probabilities."""
    n, T, K = alpha.shape
    u = rng.random((n, T))
    z = np.empty((n, T), dtype=int)
    z[:, -1] = (alpha[:, -1].cumsum(1) > u[:, -1:]).argmax(1)
    for t in range(T - 2, -1, -1):
        w = alpha[:, t] * A[:, z[:, t + 1]].T      # alpha_t(i) * A(i, z_{t+1})
        w /= w.sum(1, keepdims=True)
        z[:, t] = (w.cumsum(1) > u[:, t:t + 1]).argmax(1)
    return z


# ---- fitting -------------------------------------------------------------------------------

def init_params(O, E, K):
    r = (O / E).ravel()
    theta = np.quantile(r, (np.arange(K) + 0.5) / K)
    if K == 1:
        return np.array([r.mean()]), np.ones((1, 1))
    A = np.full((K, K), 1.0 / K) if IID else np.full((K, K), 0.3 / (K - 1))
    if not IID:
        np.fill_diagonal(A, 0.7)
    return theta, A


def fit_em(O, E, K, n_iter=300, tol=1e-7):
    """Baum-Welch on the day totals. Returns the point estimate (theta, A)."""
    theta, A = init_params(O, E, K)
    last = -np.inf
    for _ in range(n_iter):
        ll = day_loglik(O, E, theta)
        alpha, L, c = filter_seqs(ll, A, stationary(A))
        total = np.log(c).sum() + ll.max(axis=2).sum()
        beta = np.ones_like(alpha)
        for t in range(O.shape[1] - 2, -1, -1):
            beta[:, t] = ((L[:, t + 1] * beta[:, t + 1]) @ A.T) / c[:, t + 1:t + 2]
        gamma = alpha * beta
        xi = np.einsum("nti,ntj->ij", alpha[:, :-1], L[:, 1:] * beta[:, 1:] / c[:, 1:, None]) * A
        theta = np.maximum((gamma * O[..., None]).sum((0, 1)) / (gamma * E[..., None]).sum((0, 1)), 1e-3)
        A = (xi + EM_PSEUDO) / (xi + EM_PSEUDO).sum(1, keepdims=True)
        if IID:   # every row equal to the (smoothed) state frequencies
            A = np.tile((gamma.sum((0, 1)) + EM_PSEUDO) / (gamma.sum() + K * EM_PSEUDO), (K, 1))
        perm = np.argsort(theta)
        theta, A = theta[perm], A[np.ix_(perm, perm)]
        if total - last < tol:
            break
        last = total
    return theta, A


def fit_gibbs(O, E, K, init, rng, n_iter=N_ITER, burn=BURN, thin=THIN):
    """Gibbs sampler for theta and A, starting from the EM estimate. Returns a list of (theta, A) draws."""
    theta, A = init
    a0, b0 = THETA_PRIOR
    draws = []
    for it in range(n_iter):
        alpha, _, _ = filter_seqs(day_loglik(O, E, theta), A, stationary(A))
        z = ffbs(alpha, A, rng)
        theta = np.array([rng.gamma(a0 + O[z == k].sum(), 1.0 / (b0 + E[z == k].sum())) for k in range(K)])
        counts = np.zeros((K, K))
        np.add.at(counts, (z[:, :-1].ravel(), z[:, 1:].ravel()), 1)
        if IID:   # state frequencies, every row equal
            A = np.tile(rng.dirichlet(DIRICHLET + counts.sum(0)), (K, 1))
        else:
            A = np.vstack([rng.dirichlet(DIRICHLET + counts[k]) for k in range(K)])
        perm = np.argsort(theta)                      # keep state 0 the quietest
        theta, A = theta[perm], A[np.ix_(perm, perm)]
        if it >= burn and (it - burn) % thin == 0:
            draws.append((theta.copy(), A.copy()))
    return draws


def fit_params(data, K, rng, em_only):
    O = data.O[:, :data.T_fit]
    E = data.E[:, :data.T_fit] * data.ell[:, :data.T_fit]     # expected trips scaled by the station level
    theta, A = fit_em(O, E, K)
    return [(theta, A)] if em_only else fit_gibbs(O, E, K, (theta, A), rng)


# ---- station level -------------------------------------------------------------------------

def station_levels(O_tot, E_tot, delta, prior=LEVEL_PRIOR):
    """(stations, days) level known before each day, from earlier days only.

    Discounted Gamma-Poisson: before a day the Gamma(a, b) posterior of the earlier days is multiplied by
    delta (same mean, wider), then the day's observed trips add to a and its expected trips add to b.
    The level is a / b, the discounted observed / expected ratio. The first day has level 1.
    """
    n, T = O_tot.shape
    a, b = np.full(n, prior), np.full(n, prior)
    ell = np.empty((n, T))
    for t in range(T):
        ell[:, t] = a / b
        a, b = delta * a + O_tot[:, t], delta * b + E_tot[:, t]
    return ell


def set_level(data, delta):
    """Attach the station level (all ones when delta is None) to the data."""
    data.ell = np.ones(data.O.shape) if delta is None else station_levels(data.O, data.E, delta)
    return data


# ---- data and forecasts --------------------------------------------------------------------

def prepare(hourly, fit_splits, n0):
    """Attach M2's rates (fit on fit_splits) and build the per-day totals the HMM works on."""
    fit = hourly[hourly["split"].isin(fit_splits)]
    post = fit_posterior(fit, n0)
    h = hourly.join(post[["lamD", "lamR"]], on=GROUP)
    if h[["lamD", "lamR"]].isna().any().any():
        raise ValueError("Some rows belong to a group with no fitting hours")
    date = pd.to_datetime(h["date"])
    s = h["station"].map({st: i for i, st in enumerate(sorted(h["station"].unique()))}).to_numpy()
    t = (date - date.min()).dt.days.to_numpy()
    obs, exp = (h["D"] + h["R"]).to_numpy(float), (h["lamD"] + h["lamR"]).to_numpy(float)
    O, E = np.zeros((s.max() + 1, t.max() + 1)), np.zeros((s.max() + 1, t.max() + 1))
    np.add.at(O, (s, t), obs)
    np.add.at(E, (s, t), exp)

    def before_this_hour(x):          # totals earlier the same day
        return pd.Series(x).groupby([s, t]).cumsum().to_numpy() - x

    data = SimpleNamespace(
        h=h, post=post, s=s, t=t, O=O, E=E, O_sofar=before_this_hour(obs), E_sofar=before_this_hour(exp),
        T_fit=int(t[h["split"].isin(fit_splits).to_numpy()].max()) + 1,
        g_idx=post.index.get_indexer(pd.MultiIndex.from_frame(h[GROUP])))
    return set_level(data, None)


def state_weights(params, data, protocol):
    """(draws, rows, K): probability of each state for every row's day, for each parameter draw."""
    s, t = data.s, data.t
    E_eff = data.E * data.ell
    E_sofar = (data.E_sofar * data.ell[s, t])[:, None]
    O_sofar = data.O_sofar[:, None]
    out = []
    for theta, A in params:
        pi0 = stationary(A)
        if protocol == "start_of_day":
            out.append(np.broadcast_to(pi0, (len(s), len(pi0))))
            continue
        alpha, _, _ = filter_seqs(day_loglik(data.O, E_eff, theta), A, pi0)   # filtered state after each finished day
        prior = np.empty_like(alpha)
        prior[:, 0] = pi0
        prior[:, 1:] = alpha[:, :-1] @ A              # yesterday's filtered state pushed through A
        logw = np.log(prior[s, t] + 1e-300) + O_sofar * np.log(theta) - E_sofar * theta
        w = np.exp(logw - logw.max(1, keepdims=True))
        out.append(w / w.sum(1, keepdims=True))
    return np.array(out)


def forecast(data, params, protocol, split, rng, chunk=400):
    """P(net outflow >= 5) for every row in `split`, mixing over states and parameter draws."""
    S = len(params)
    n_per = N_DRAWS // S
    n = S * n_per
    lamD, lamR = draw_rates(data.post, n, rng)
    W = state_weights(params, data, protocol)
    thetas = np.array([th for th, _ in params])        # (draws, K)
    level = data.ell[data.s, data.t]
    idx = np.flatnonzero((data.h["split"] == split).to_numpy())
    p = np.empty(len(idx))
    for a in range(0, len(idx), chunk):
        sel = idx[a:a + chunk]
        theta = np.empty((len(sel), n))
        for m in range(S):
            cdf = W[m, sel].cumsum(1)
            cdf[:, -1] = 1.0
            z = (cdf[:, None, :] > rng.random((len(sel), n_per, 1))).argmax(2)
            theta[:, m * n_per:(m + 1) * n_per] = thetas[m][z]
        g, lvl = data.g_idx[sel], level[sel][:, None]
        p[a:a + chunk] = simulate_event_prob(lamD[g] * lvl, lamR[g] * lvl, theta, rng=rng)
    return p


def write_preds(rows, preds, split):
    out = PREDS / split
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for protocol, p in preds.items():
        path = out / f"preds_{TAG}_{protocol}.csv"
        rows[["station", "ts"]].assign(p=p, y=rows["y"].to_numpy()).to_csv(path, index=False)
        paths.append(path)
    return paths


def chosen():
    c = json.loads(CHOICE.read_text())
    if not NO_LEVEL and c.get("delta") is None:
        raise SystemExit(f"{CHOICE.name} has no delta (it is from an older version). Run python models/hmm.py first.")
    return c["K"], c.get("delta")


def summarize(params, delta):
    thetas, As = np.array([p[0] for p in params]), np.array([p[1] for p in params])
    theta_m, A_m = thetas.mean(0), As.mean(0)
    return {"delta": delta, "theta_mean": theta_m.round(3).tolist(), "theta_sd": thetas.std(0).round(3).tolist(),
            "A_mean": A_m.round(3).tolist(), "stationary": stationary(A_m).round(3).tolist(),
            "mean_run_days": (1 / (1 - np.diag(A_m))).round(2).tolist()}


def describe(K, delta):
    return f"K = {K}" + ("" if delta is None else f", delta = {delta}")


# ---- modes ---------------------------------------------------------------------------------

def tune(hourly, em_only):
    n0 = chosen_n0()
    data = prepare(hourly, ["train"], n0)
    val = data.h[data.h["split"] == "val"]
    rng = np.random.default_rng(SEED)
    results, store = [], {}
    for delta in ([None] if NO_LEVEL else DELTA_GRID):
        set_level(data, delta)
        for K in K_GRID:
            params = fit_params(data, K, rng, em_only)
            preds = {pr: forecast(data, params, pr, "val", rng) for pr in PROTOCOLS}
            store[(K, delta)] = (params, preds)
            for pr in PROTOCOLS:
                results.append({"K": K, "delta": delta, "protocol": pr,
                                "brier": round(brier(preds[pr], val["y"].to_numpy()), 4)})
    table = pd.DataFrame(results)
    print(f"September Brier ({TAG}; M2 prior weight n0 = {n0}; lower is better):")
    print((table.drop(columns="delta") if NO_LEVEL else table).to_string(index=False))

    ahead = table[table["protocol"] == "hour_ahead"]
    best = ahead.loc[ahead["brier"].idxmin()]
    K, delta = int(best["K"]), (None if pd.isna(best["delta"]) else float(best["delta"]))
    params, preds = store[(K, delta)]
    rivals = [("M2", "m2"), ("M1", "m1")] + ([("final HMM", "hmm")] if TAG != "hmm" else [])
    for pr in PROTOCOLS:
        df = attach(val[["station", "ts", "y"]].assign(p=preds[pr]), hourly, "val")
        print(f"\n{TAG} with {describe(K, delta)}, {pr}, on September:")
        print(score_cuts(df).to_string())
        d, lo, hi = delta_brier(df, "p", "p_clim")
        print(f"Brier({TAG}) - Brier(climatology): {d} (95% interval {lo} to {hi})")
        for name, tag in rivals:       # negative = this run is better
            other_file = PREDS / "val" / f"preds_{tag}_{pr}.csv"
            if other_file.exists():
                other = pd.read_csv(other_file, parse_dates=["ts"])[["station", "ts", "p"]].rename(columns={"p": "p_other"})
                both = df.merge(other, on=["station", "ts"], validate="1:1")
                d, lo, hi = delta_brier(both, "p", "p_other")
                print(f"Brier({TAG}) - Brier({name}): {d} (95% interval {lo} to {hi})")

    CHOICE.write_text(json.dumps({"K": K, "delta": delta}))
    PARAMS.write_text(json.dumps(summarize(params, delta), indent=2))
    paths = write_preds(val, preds, "val")
    print(f"\nPicked {describe(K, delta)}. Saved {CHOICE.name}, {PARAMS.name} and {paths[0].parent}/preds_{TAG}_*.csv.")
    print("Fitted parameters:", json.dumps(summarize(params, delta)))


def final(hourly, em_only):
    """Refit the September pick on June-September and predict October. Prints no October scores."""
    if not CHOICE.exists():
        raise SystemExit("Run python models/hmm.py " + " ".join(a for a in sys.argv[1:] if a != "--final")
                         + " first to pick K and delta on September.")
    K, delta = chosen()
    data = set_level(prepare(hourly, ["train", "val"], chosen_n0()), delta)
    rng = np.random.default_rng(SEED)
    params = fit_params(data, K, rng, em_only)
    test = data.h[data.h["split"] == "test"]
    preds = {pr: forecast(data, params, pr, "test", rng) for pr in PROTOCOLS}
    paths = write_preds(test, preds, "test")
    print(f"Refit {describe(K, delta)} on June-September. Saved {paths[0].parent}/preds_{TAG}_*.csv ({len(test):,} rows).")


def checks(hourly, em_only):
    """Fitted parameters and a posterior predictive check on training data only (station level not applied)."""
    n0 = chosen_n0()
    K, delta = chosen()
    data = set_level(prepare(hourly, ["train"], n0), delta)
    rng = np.random.default_rng(SEED)
    params = fit_params(data, K, rng, em_only)
    print(f"{TAG} with {describe(K, delta)} fit on June-August (M2 n0 = {n0}):")
    print(json.dumps(summarize(params, delta), indent=2))

    # Simulate one hour per draw for every group: M2 (theta = 1) vs the HMM with theta drawn
    # from the stationary distribution, which is what the start-of-day forecast implies.
    S = len(params)
    n_per = N_DRAWS // S
    lamD, lamR = draw_rates(data.post, S * n_per, rng)
    G = len(data.post)
    theta = np.concatenate([th[rng.choice(K, size=(G, n_per), p=stationary(A))] for th, A in params], axis=1)
    net_m2 = rng.poisson(lamD) - rng.poisson(lamR)
    net_hmm = rng.poisson(lamD * theta) - rng.poisson(lamR * theta)
    sim = pd.DataFrame({"m2_event": (net_m2 >= THRESHOLD).mean(1), "hmm_event": (net_hmm >= THRESHOLD).mean(1),
                        "m2_var": net_m2.var(1, ddof=1), "hmm_var": net_hmm.var(1, ddof=1)}, index=data.post.index)
    train = hourly[hourly["split"] == "train"]
    obs = train.groupby(GROUP).agg(obs_event=("y", "mean"), obs_var=("net", "var"))
    stations = pd.read_parquet(PROCESSED / "stations.parquet")[["station", "role"]]
    ppc = obs.join(sim).reset_index().merge(stations, on="station")
    ppc["peak"] = ppc["hour"].isin(PEAK_HOURS)
    ppc.to_csv(PPC, index=False)
    cols = ["obs_event", "m2_event", "hmm_event", "obs_var", "m2_var", "hmm_var"]
    print("\nPosterior predictive check, group means (station x hour x day type):")
    print(ppc.groupby(["role", "peak"])[cols].mean().round(3).to_string())
    print("\nThe HMM is doing its job if hmm_var is closer to obs_var than m2_var, most in peak hours.")
    print(f"Saved {PPC.name}.")


def main():
    hourly = load_hourly().sort_values(["station", "ts"]).reset_index(drop=True)
    em_only = "--em" in sys.argv
    if "--final" in sys.argv:
        final(hourly, em_only)
    elif "--checks" in sys.argv:
        checks(hourly, em_only)
    else:
        tune(hourly, em_only)


if __name__ == "__main__":
    main()
