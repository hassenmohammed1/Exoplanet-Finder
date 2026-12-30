# Exoplanet Finder

A machine learning project that uses NASA's Kepler data to tell likely planets apart from false positives.

## How it works

1. Downloads the Kepler Objects of Interest (cumulative) table from the NASA Exoplanet Archive.
2. Trains a random forest on objects marked **CONFIRMED** or **FALSE POSITIVE**.
3. Tests it on stars it did not see during training.
4. Retrains on all the labelled objects and ranks the **CANDIDATE** ones by how planet-like they look.

The model uses measurements such as orbital period, transit depth, planet radius and star temperature. It leaves out `koi_score`, `koi_pdisposition` and the `koi_fpflag_*` columns, which would leak the answer.

## How to run

You need Python 3 and an internet connection for the first run.

```
pip install pandas scikit-learn joblib
python Exoplanet_finder.py
```

## Output

The script prints precision, recall, a confusion matrix, ROC AUC and the top 10 candidates. It also creates:

| File | Contents |
|---|---|
| `koi.csv` | Downloaded NASA data |
| `ranked_candidates.csv` | All candidates with their planet scores |
| `model.joblib` | The trained model |

## Limitations

A high score means an object is worth a closer look. It does not confirm a planet. The project classifies signals already found by Kepler and does not search raw light curves.

## Data source

[NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
