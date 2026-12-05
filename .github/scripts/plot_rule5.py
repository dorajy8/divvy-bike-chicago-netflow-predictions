"""Rule 5 check: did stations run empty after heavy outflow?  June-August only.

Run from the repo root:  python .github/scripts/plot_rule5.py
Reads data/processed/hourly.parquet and stations.parquet; writes
data/processed/rule5_<station>.png, rule5_profile.png and rule5_summary.csv.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from divvy_data import OUT_DIR

DEP, RET, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
EVENT, N_DAYS, N_BOOT = 5, 4, 2000
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": MUTED, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED})


def load():
    if not (OUT_DIR / "hourly.parquet").exists():
        raise SystemExit("Missing data/processed/hourly.parquet. Run build_hourly.py first.")
    h = pd.read_parquet(OUT_DIR / "hourly.parquet")
    h = h[h["split"] == "train"].copy()
    key = ["station", "hour", "day_type"]
    h["typ_D"] = h.groupby(key)["D"].transform("mean")
    h["typ_R"] = h.groupby(key)["R"].transform("mean")
    h["event"] = h["y"] == 1
    for lag in (1, 2):
        h[f"D_next{lag}"] = h.groupby("station")["D"].shift(-lag)
        h[f"typ_next{lag}"] = h.groupby("station")["typ_D"].shift(-lag)
    return h


def boot_ratio(e, num, den, rng):
    """Ratio of totals with a 95% interval, resampling whole days."""
    d = e.groupby("date")[[num, den]].sum().to_numpy()
    idx = rng.integers(0, len(d), (N_BOOT, len(d)))
    s = d[idx].sum(axis=1)
    lo, hi = np.percentile(s[:, 0] / s[:, 1], [2.5, 97.5])
    return d[:, 0].sum() / d[:, 1].sum(), lo, hi


def summarise(h, names):
    rng = np.random.default_rng(7)
    rows = []
    for sid, g in h.groupby("station"):
        e = g[g["event"]].dropna(subset=["D_next1", "D_next2"])
        r1, lo, hi = boot_ratio(e, "D_next1", "typ_next1", rng)
        r2, *_ = boot_ratio(e, "D_next2", "typ_next2", rng)
        active = e[e["typ_next1"] >= 2]  # zero departures is only odd when some are usual
        rows.append({"station": sid, "name": names[sid], "events": len(e),
                     "ratio_next_hour": round(r1, 2), "ci_low": round(lo, 2), "ci_high": round(hi, 2),
                     "ratio_2nd_hour": round(r2, 2), "busy_next_hours": len(active),
                     "zero_dep_share": round((active["D_next1"] == 0).mean(), 2),
                     "poisson_expected_zero": round(np.exp(-active["typ_next1"]).mean(), 2)})
    return pd.DataFrame(rows).sort_values("ratio_next_hour")


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.set_axisbelow(True)
    ax.set_xlim(5, 23)
    ax.set_xticks([6, 9, 12, 15, 18, 21])


def plot_days(h, sid, name):
    g = h[h["station"] == sid]
    top = g[g["event"]].groupby("date")["net"].max().sort_values(ascending=False, kind="stable").head(N_DAYS).index
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.6), sharey=True)
    for ax, date in zip(axes.flat, sorted(top)):
        d = g[g["date"] == date]
        for hour in d.loc[d["event"], "hour"]:
            ax.axvspan(hour - 0.5, hour + 0.5, color="#f0efec", lw=0)
        ax.plot(d["hour"], d["typ_D"], color=DEP, lw=1.2, ls=":", label="Typical departures")
        ax.plot(d["hour"], d["R"], color=RET, lw=2, label="Returns")
        ax.plot(d["hour"], d["D"], color=DEP, lw=2, marker="o", ms=4, label="Departures")
        ax.set_title(f"{date:%a %b %-d}", loc="left", color=INK, fontsize=10)
        style(ax)
    for ax in axes[1]:
        ax.set_xlabel("Hour of day")
    for ax in axes[:, 0]:
        ax.set_ylabel("Bikes per hour")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False, bbox_to_anchor=(0.99, 0.965))
    fig.suptitle(f"{name}: four largest-outflow days (shaded = net outflow ≥ 5)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT_DIR / f"rule5_{sid}.png", dpi=130)
    plt.close(fig)


def plot_profile(h, names):
    """Departures / typical in the hours around every event, daytime baseline = 1."""
    fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharey=True, sharex=True)
    for ax, (sid, name) in zip(axes.flat, names.items()):
        g = h[h["station"] == sid].sort_values("ts").reset_index(drop=True)
        ks = range(-3, 5)
        ev = g.index[g["event"]]
        ys = []
        for k in ks:
            i = ev + k
            i = i[(i >= 0) & (i < len(g))]
            ys.append(g.loc[i, "D"].sum() / g.loc[i, "typ_D"].sum())
        ax.axhline(1, color=MUTED, lw=1, ls=":")
        ax.axvspan(-0.5, 0.5, color="#f0efec", lw=0)
        ax.plot(list(ks), ys, color=DEP, lw=2, marker="o", ms=5)
        ax.annotate(f"{ys[4]:.2f}", (1, ys[4]), xytext=(4, 7), textcoords="offset points", color=INK)
        ax.set_title(f"{name}\n{len(ev)} events", loc="left", fontsize=9.5, color=INK)
        ax.grid(axis="y", color=GRID, lw=0.7)
        ax.set_axisbelow(True)
    for ax in axes[1]:
        ax.set_xlabel("Hours from the event")
    for ax in axes[:, 0]:
        ax.set_ylabel("Departures ÷ typical")
    fig.suptitle("Departures around net outflow ≥ 5 hours (1 = typical for that hour and day type)", x=0.01, ha="left", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(OUT_DIR / "rule5_profile.png", dpi=130)
    plt.close(fig)


def main():
    h = load()
    names = pd.read_parquet(OUT_DIR / "stations.parquet").set_index("station")["station_name"].to_dict()
    s = summarise(h, names)
    s.to_csv(OUT_DIR / "rule5_summary.csv", index=False)
    print(s.to_string(index=False))
    plot_profile(h, names)
    for sid, name in names.items():
        plot_days(h, sid, name)


if __name__ == "__main__":
    main()
