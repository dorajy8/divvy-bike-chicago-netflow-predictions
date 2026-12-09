"""Regularized logistic regression baseline (non-Bayesian probability forecast).

L2-regularized logistic regression on the binary high-outflow event y, using one-hot encoded
station, time block and day type, plus station x time block interactions. The interactions let it
learn station-specific peak hours, matching the group structure of the Bayesian models.
It uses no lags, so the forecast is known at the start of the day and is the same under both protocols.

Run from the repo root:
  python models/logreg.py           fit on June-August, tune C on September, write September predictions
  python models/logreg.py --final   refit the September pick on June-September, write October predictions

Predictions go to data/processed/preds/<split>/preds_logreg_<protocol>.csv (station, ts, p, y).
Score them with models/evaluate.py.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from evaluate import PREDS, PROCESSED, attach, brier, delta_brier, load_hourly, score_cuts

CATEGORICAL = ["station", "block", "day_type", "station_block"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100]
PROTOCOLS = ["start_of_day", "hour_ahead"]
CHOICE = PROCESSED / "logreg_choice.json"


def features(h):
    x = h[["station", "block", "day_type"]].copy()
    x["station_block"] = h["station"] + "_" + h["block"]
    return x


def make_model(C):
    # LogisticRegression's default penalty is L2; C is the inverse regularization strength.
    return make_pipeline(OneHotEncoder(handle_unknown="ignore"),
                         LogisticRegression(C=C, max_iter=5000))


def fit_predict(C, fit_rows, predict_rows):
    model = make_model(C).fit(features(fit_rows), fit_rows["y"])
    return model.predict_proba(features(predict_rows))[:, 1]


def write_preds(rows, p, split):
    out = PREDS / split
    out.mkdir(parents=True, exist_ok=True)
    frame = rows[["station", "ts"]].assign(p=p, y=rows["y"].to_numpy())
    paths = []
    for protocol in PROTOCOLS:
        path = out / f"preds_logreg_{protocol}.csv"
        frame.to_csv(path, index=False)
        paths.append(path)
    return paths


def tune(hourly):
    train, val = hourly[hourly["split"] == "train"], hourly[hourly["split"] == "val"]
    y = val["y"].to_numpy()
    preds = {C: fit_predict(C, train, val) for C in C_GRID}
    table = pd.DataFrame({"C": C_GRID, "brier": [round(brier(preds[C], y), 5) for C in C_GRID]})
    print("September Brier by C (lower is better):")
    print(table.to_string(index=False))
    C = float(table.loc[table["brier"].idxmin(), "C"])

    df = attach(val[["station", "ts", "y"]].assign(p=preds[C]), hourly, "val")
    print(f"\nLogistic regression with C = {C} on September:")
    print(score_cuts(df).to_string())
    d, lo, hi = delta_brier(df, "p", "p_clim")
    print(f"\nBrier(logreg) - Brier(climatology): {d} (95% interval {lo} to {hi})")

    CHOICE.write_text(json.dumps({"C": C}))
    paths = write_preds(val, df["p"].to_numpy(), "val")
    print(f"\nPicked C = {C}. Saved {CHOICE.name} and {paths[0].parent}/preds_logreg_*.csv.")


def final(hourly):
    """Refit the September pick on June-September and predict October. Prints no October scores."""
    if not CHOICE.exists():
        raise SystemExit("Run python models/logreg.py first to pick C on September.")
    C = json.loads(CHOICE.read_text())["C"]
    fit_rows = hourly[hourly["split"].isin(["train", "val"])]
    test = hourly[hourly["split"] == "test"]
    paths = write_preds(test, fit_predict(C, fit_rows, test), "test")
    print(f"Refit C = {C} on June-September. Saved {paths[0].parent}/preds_logreg_*.csv ({len(test):,} rows).")


def main():
    hourly = load_hourly().sort_values(["station", "ts"]).reset_index(drop=True)
    final(hourly) if "--final" in sys.argv else tune(hourly)


if __name__ == "__main__":
    np.random.seed(7)
    main()
