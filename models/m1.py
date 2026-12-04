"""M1: XGBoost classifier with lags (picked on September over L2 logistic regression on the same features).

Run from the repo root:
  python models/m1.py           fit on June-August, tune on September, write September predictions
  python models/m1.py --final   refit the September pick on June-September, write October predictions

Both write data/processed/preds/<split>/preds_m1_hour_ahead.csv (station, ts, p, y).
Score them with models/evaluate.py. M1 uses lags, so it is scored on the hour-ahead protocol only.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

from evaluate import PREDS, PROCESSED, attach, brier, delta_brier, load_hourly, score_cuts

CATEGORICAL = ["station", "hour", "day_type", "station_block"]
NUMERIC = ["D_lag1", "R_lag1", "net_lag1", "D_sofar", "R_sofar", "net_lastweek"]
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1, 3, 10, 100]
XGB_GRID = [{"max_depth": d, "n_estimators": n, "min_child_weight": w}
            for d in (2, 3, 4) for n in (100, 300) for w in (1, 10)]
CHOICE = PROCESSED / "m1_choice.json"


def features(h):
    x = h[CATEGORICAL[:3] + NUMERIC].copy()
    x["station_block"] = h["station"] + "_" + h["block"]
    x[NUMERIC] = x[NUMERIC].astype(float)
    return x


def preprocess():
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])


def make_model(kind, params):
    if kind == "logistic":
        return make_pipeline(preprocess(), LogisticRegression(C=params["C"], max_iter=5000))
    return make_pipeline(preprocess(), XGBClassifier(
        learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=7, n_jobs=4, **params))


def fit_predict(kind, params, fit_rows, predict_rows):
    # The first hours of June have no lag history; they are left out of fitting.
    fit_rows = fit_rows.dropna(subset=NUMERIC)
    if predict_rows[NUMERIC].isna().any().any():
        raise ValueError("Missing lag features in the rows to predict")
    model = make_model(kind, params).fit(features(fit_rows), fit_rows["y"])
    return model.predict_proba(features(predict_rows))[:, 1]


def write_preds(rows, p, split):
    out = PREDS / split
    out.mkdir(parents=True, exist_ok=True)
    path = out / "preds_m1_hour_ahead.csv"
    rows[["station", "ts"]].assign(p=p, y=rows["y"].to_numpy()).to_csv(path, index=False)
    return path


def tune(hourly):
    train, val = hourly[hourly["split"] == "train"], hourly[hourly["split"] == "val"]
    results, preds = [], {}
    for kind, grid in (("logistic", [{"C": c} for c in C_GRID]), ("xgboost", XGB_GRID)):
        for params in grid:
            p = fit_predict(kind, params, train, val)
            results.append({"kind": kind, "params": params, "brier": brier(p, val["y"].to_numpy())})
            preds[(kind, json.dumps(params))] = p
    table = pd.DataFrame(results).sort_values("brier")
    print("September Brier by setting (lower is better):")
    print(table.assign(params=table["params"].map(json.dumps)).to_string(index=False))

    best = {k: table[table["kind"] == k].iloc[0] for k in ("logistic", "xgboost")}
    choice = min(best.values(), key=lambda r: r["brier"])

    # Both tuned models side by side on September, plus the paired difference.
    df = attach(val[["station", "ts", "y"]].assign(
        p_logistic=preds[("logistic", json.dumps(best["logistic"]["params"]))],
        p_xgboost=preds[("xgboost", json.dumps(best["xgboost"]["params"]))],
        p=lambda d: d[f"p_{choice['kind']}"]), hourly, "val")
    for kind in ("logistic", "xgboost"):
        print(f"\n{kind} {json.dumps(best[kind]['params'])} on September:")
        print(score_cuts(df, f"p_{kind}").to_string())
    d, lo, hi = delta_brier(df, "p_logistic", "p_xgboost")
    print(f"\nBrier(logistic) - Brier(xgboost) on September: {d} (95% interval {lo} to {hi})")

    CHOICE.write_text(json.dumps({"kind": choice["kind"], "params": choice["params"]}))
    path = write_preds(val, df["p"].to_numpy(), "val")
    print(f"\nPicked {choice['kind']} {json.dumps(choice['params'])}. Saved {CHOICE.name} and {path}.")


def final(hourly):
    """Refit the September pick on June-September and predict October. Prints no October scores."""
    if not CHOICE.exists():
        raise SystemExit("Run python models/m1.py first to pick the model on September.")
    choice = json.loads(CHOICE.read_text())
    fit_rows = hourly[hourly["split"].isin(["train", "val"])]
    test = hourly[hourly["split"] == "test"]
    p = fit_predict(choice["kind"], choice["params"], fit_rows, test)
    path = write_preds(test, p, "test")
    print(f"Refit {choice['kind']} {json.dumps(choice['params'])} on June-September. Saved {path} ({len(p):,} rows).")


def main():
    hourly = load_hourly().sort_values(["station", "ts"]).reset_index(drop=True)
    final(hourly) if "--final" in sys.argv else tune(hourly)


if __name__ == "__main__":
    np.random.seed(7)
    main()
