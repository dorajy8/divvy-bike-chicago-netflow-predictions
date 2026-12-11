<picture>
  <source media="(prefers-color-scheme: dark)" srcset=".github/assets/banner-dark.png">
  <img alt="The University of Chicago, MS in Applied Data Science. ADSP 32014 course project." src=".github/assets/banner-light.png">
</picture>

# Bayesian Forecasting of High Net Bike Outflow at Chicago Divvy Stations

Will a Divvy bike-share station lose five or more bikes, net, in the next hour?
Divvy rebalances its stations by truck. A calibrated probability for each station and hour shows crews which stations to restock first, and how sure the forecast is.

## Summary

We used 4.04 million Divvy trips from June to October 2026 to build an hourly table of departures and returns for six Chicago stations: three in the Loop and three in Hyde Park, with one commuter, one leisure and one balanced station in each area.
An hour counts as an event when departures minus returns is 5 or more. That happens in 6.5% of training hours, but in 35% of weekday 4pm hours.

We tested whether departures and returns rise and fall together with how busy a day is, instead of being independent.
We compared four Bayesian models, each adding one assumption, against two non-Bayesian baselines:

- **M2:** independent Gamma-Poisson rates for departures and returns.
- **M3:** a shared daily busyness factor θ that multiplies both rates and is updated hour by hour.
- **HMM:** quiet, typical or busy day states, plus a drifting station level.
- **Bayesian GLM:** hierarchical negative-binomial regressions, partially pooled across stations, on the day's running totals.
- **Baselines:** XGBoost with lags, and an L2 logistic regression.

Every model was tuned on September and scored once on October, using the Brier score and its skill against climatology.

**Headline result:** the Bayesian GLM scored best on October (Brier 0.0588, 4.1% better than climatology).
Updating busyness during the day helps: hour-ahead M3 beats M2 by 0.0020 Brier (95% interval 0.0005 to 0.0038).
A shared busyness factor alone does not help at the start of the day (M3 and M2 are tied), so our hypothesis was not supported there.
The GLM, M3 and the HMM all edge XGBoost, but over 31 test days none of those gaps is outside its interval.
The Bayesian models' extra value is their uncertainty and how easy they are to interpret.

## Team and contributions

<!-- At the end of the quarter, each team member adds their own line in their own pull request. -->

- Sharon Lee (@https://github.com/sharon-lee78): Built M2 and M3 bayesian models, evaluated against baseline models, Presentation slides
- Emily Xue ([@https://github.com/emilyxue003): Built Bayesian GLM and HMM models, evaluated against baseline models, Presentation slides
- Dora Jiayue Li ([@https://github.com/dorajy8):Data Extraction, Cleaning, Transformation, XG boost & Logistic Baseline models, Define evaluation Metrics, Presentation slides

## Getting started

1. Clone the repository and create a Python environment:

   ```sh
   git clone https://github.com/uchicago-dsi-bayesianml/au26-guardians-of-the-graph.git
   cd au26-guardians-of-the-graph
   python -m venv .venv && source .venv/bin/activate
   pip install pandas pyarrow matplotlib scipy scikit-learn xgboost pymc
   ```

2. Get the data. Either download the `processed` folder from the team Google Drive into `data/processed/`, or build it from the raw Divvy files as described in [data/README.md](data/README.md).

3. Fit and tune each model on September. Run M2 before M3, because M3 reads M2's choice:

   ```sh
   python models/m1.py
   python models/logreg.py
   python models/m2.py
   python models/m3.py
   python models/hmm.py
   python models/glm.py
   python models/evaluate.py val
   ```

4. Once every model is tuned, refit on June to September and score October:

   ```sh
   for m in m1 logreg m2 m3 hmm glm; do python models/$m.py --final; done
   python models/evaluate.py test
   ```

Run every command from the repository root.

## Data

Data files are never committed to this repository.
See [data/README.md](data/README.md) for where the data comes from and how to get it.

## Project structure

- `data/`: where the data goes (git ignores it). [data/README.md](data/README.md) explains the sources, the cleaning and every processed file.
- `.github/scripts/`: the data pipeline. `select_stations.py` screens stations, `build_hourly.py` builds the hourly modeling table, and `plot_rule5.py` makes the station check plots.
- [`models/m1.py`](models/m1.py): M1, XGBoost with lags and running totals (non-Bayesian).
- [`models/logreg.py`](models/logreg.py): L2 logistic regression baseline (non-Bayesian).
- [`models/m2.py`](models/m2.py): M2, independent Gamma-Poisson.
- [`models/m3.py`](models/m3.py): M3, shared-rate Gamma-Poisson with daily busyness θ.
- [`models/hmm.py`](models/hmm.py): HMM with day states and a station level, fit by Gibbs sampling.
- [`models/glm.py`](models/glm.py): Bayesian hierarchical negative-binomial GLM, fit with PyMC (NUTS).
- [`models/evaluate.py`](models/evaluate.py): shared scoring (Brier, skill, log loss, reliability, paired bootstrap) for every prediction file.

## Results

October test set: 6 stations × 31 days × 24 hours = 4,464 station-hours, with an 8.4% event rate.
Lower Brier and log loss are better.
Skill is 1 − Brier / Brier of climatology, where climatology is the training event rate per station, hour and day type.

| Model | Protocol | Brier | Skill vs climatology | Log loss |
|---|---|---|---|---|
| Climatology (reference) | either | 0.0613 | 0 | 0.252 |
| Logistic regression | both | 0.0659 | −7.5% | 0.240 |
| M1 XGBoost | hour ahead | 0.0604 | +1.5% | 0.211 |
| M2 independent Gamma-Poisson | both | 0.0617 | −0.6% | 0.239 |
| M3 shared-rate Gamma-Poisson | start of day / hour ahead | 0.0616 / 0.0596 | −0.6% / +2.7% | 0.236 / 0.214 |
| HMM with station level | start of day / hour ahead | 0.0601 / 0.0602 | +2.0% / +1.8% | 0.219 / 0.216 |
| **Bayesian GLM** | hour ahead | **0.0588** | **+4.1%** | **0.203** |

- **Shared busyness alone doesn't help.** At the start of the day, M3 (0.0616) and M2 (0.0617) are tied.
- **Updating during the day does help.** Hour-ahead M3 beats M2 by 0.0020 Brier (95% paired bootstrap interval over days: 0.0005 to 0.0038).
- **The station level matters.** The HMM's start-of-day forecast beats M2 and M3 with no same-day data, because its station level tracks the jump in Hyde Park traffic in late September.
- **The top models are close.** The GLM, M3 and the HMM edge XGBoost on October, but no gap is outside its interval, and XGBoost had the lowest Brier on September.
- **Most of the gains are in Hyde Park.** For example, the GLM's skill is 7.7% in Hyde Park and 0.1% in the Loop.

All numbers come from `python models/evaluate.py test`, which scores the prediction files in `data/processed/preds/test/`.

**Limitations:** trips measure usage, not demand, because empty or full docks cap departures and returns. 21% of trip starts have no station ID, so traffic is undercounted. With only 31 test days, the intervals are wide.

## About this project

This project started in Bayesian Machine Learning with Generative AI Applications (ADSP 32014), part of the Master of Science in Applied Data Science at the University of Chicago.

## Continuing your project

To keep working on this project in your own GitHub account, make a standalone copy with the full history instead of a fork.
Commits in a fork don't count on your GitHub profile, and copying only the files would erase who wrote what.

1. Create a new, empty repository in your account, without a README or license.
2. Run these commands, replacing the placeholders:

   ```sh
   git clone --bare https://github.com/uchicago-dsi-bayesianml/<this-repo>.git
   cd <this-repo>.git
   git push --mirror https://github.com/<your-username>/<new-repo>.git
   cd .. && rm -rf <this-repo>.git
   ```

3. At the top of your copy's README, add a line saying it started as this course project, with a link back to this repository.
   That link credits your teammates.

Issues, pull requests, and reviews stay here, so keep linking to this repository when you show the course work.
Only make your copy public if this repository has a license that allows it, or if every teammate agrees.
Never copy data that's covered by a data use agreement into your own account.
