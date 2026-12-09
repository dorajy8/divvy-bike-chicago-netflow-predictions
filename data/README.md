<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../.github/assets/banner-dark.png">
  <img alt="The University of Chicago, MS in Applied Data Science. ADSP 32014 course project." src="../.github/assets/banner-light.png">
</picture>

# Data

Data files are never committed to this repository.
Git ignores everything in this folder except this README.

- **Source:** [Divvy system data](https://divvybikes.com/system-data), the public trip files for Chicago's bike share. Each row is one trip.
- **Terms:** the [Divvy Data License Agreement](https://divvybikes.com/data-license-agreement). Read it before downloading. Share the raw and processed files only with the team, through the team Google Drive folder, never through git.
- **Files we use:** five monthly files, June to October 2026: `202606-divvy-tripdata.csv` to `202610-divvy-tripdata.csv` (about 4.04 million trips).

## Getting the data

You can either download the processed files or build them yourself.

### Option 1: download the processed files

Download the `processed` folder from the team Google Drive and put it at `data/processed/`.
This is enough to fit and score models.

### Option 2: build them from the raw files

1. Download the five monthly zip files from the [Divvy trip data index](https://divvy-tripdata.s3.amazonaws.com/index.html), unzip them, and put the CSVs in `data/Raw data/` (the folder name has a space):

   ```
   data/
   ├── README.md
   └── Raw data/
       ├── 202606-divvy-tripdata.csv
       ├── 202607-divvy-tripdata.csv
       ├── 202608-divvy-tripdata.csv
       ├── 202609-divvy-tripdata.csv
       └── 202610-divvy-tripdata.csv
   ```

2. Install the packages: `pip install pandas pyarrow matplotlib`.
3. From the repo root, run these scripts in order:

   ```sh
   python .github/scripts/select_stations.py   # station screen, rules 1-3 (about 1 minute)
   python .github/scripts/build_hourly.py      # cleaned trips and the modeling table (about 10 seconds)
   python .github/scripts/plot_rule5.py        # rule 5 check plots (needs build_hourly.py first)
   ```

   Each script creates `data/processed/` if it doesn't exist.
   Rebuilding from the same raw files gives byte-identical outputs.

## What's in `data/processed/`

| File | Made by | Contents |
|---|---|---|
| `hourly.parquet` | `build_hourly.py` | The modeling table: 6 stations × 153 days × 24 hours = 22,032 rows. Columns and definitions are in the methodology doc, Data pipeline section. Every model reads only this file. |
| `stations.parquet` | `build_hourly.py` | The six locked stations, with area, role and name. |
| `trips_clean.parquet` | `build_hourly.py` | All cleaned trips for every station (about 173 MB), for EDA. |
| `station_screen.csv` | `select_stations.py` | Rules 1–4 metrics for every Loop and Hyde Park station. |
| `missing_ids_by_area.csv` | `select_stations.py` | Share of trips without a station ID, by area and month. |
| `rule5_*.png`, `rule5_summary.csv` | `plot_rule5.py` | Departures after heavy outflow (rule 5 check), June–August. |
| `preds/<split>/preds_<model>_<protocol>.csv` | each model in `models/` | Forecasts with columns station, ts, p, y. `models/evaluate.py` scores them. |
| `m1_choice.json` | `models/m1.py` | The M1 model and settings picked on September. |
| `logreg_choice.json` | `models/logreg.py` | The logistic regression baseline's C picked on September. |

The `split` column in `hourly.parquet` marks train (June–August), val (September) and test (October).
Don't look at October results until every model is tuned on September.

To fit models you also need `pip install scikit-learn xgboost`, and `pip install pymc` for `models/glm.py`. Then:

```sh
python models/m1.py          # tune M1 on September, write September predictions
python models/logreg.py      # tune the logistic regression baseline on September
python models/evaluate.py val         # score every September prediction file
python models/m1.py --final  # refit on June-September, write October predictions
python models/logreg.py --final
```

## Cleaning, in short

- Station IDs are trimmed of spaces. June has `" CHI02331"` with a leading space.
- `ride_id` is read as text. It's hex in June–September and all digits in October.
- Trips that end before they start, or last more than 24 hours, are dropped (3,192 trips).
- About 21% of trip starts and a similar share of trip ends have no station ID (34% of trips are missing at least one). Almost all are e-bikes. Their coordinates are rounded to about 1 km, so they can't be matched to a station, and that end of the trip is left out of the counts.
- The June–September files are split by when a trip ended, and October by when it started. So trips that cross midnight from September 30 to October 1 are missing from both.
