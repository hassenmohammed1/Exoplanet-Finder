"""Exoplanet finder: learns from NASA Kepler data to tell planets from false positives."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline

URL = ("https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
       "query=select+*+from+cumulative&format=csv")
CACHE = Path("koi.csv")

# Physical measurements only. koi_score, koi_pdisposition and koi_fpflag_* are
# left out on purpose: they come from the vetting itself and would leak the answer.
FEATURES = [
    "koi_period", "koi_duration", "koi_depth", "koi_impact", "koi_prad",
    "koi_teq", "koi_insol", "koi_model_snr", "koi_steff", "koi_slogg",
    "koi_srad", "koi_kepmag",
]


def load_data():
    if not CACHE.exists():
        print("Downloading data from the NASA Exoplanet Archive...")
        pd.read_csv(URL).to_csv(CACHE, index=False)
    return pd.read_csv(CACHE)


def main():
    df = load_data()
    known = df[df.koi_disposition.isin(["CONFIRMED", "FALSE POSITIVE"])]
    X = known[FEATURES]
    y = (known.koi_disposition == "CONFIRMED").astype(int)

    # Keep all signals from one star on the same side of the split.
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(X, y, groups=known.kepid))

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(n_estimators=400, min_samples_leaf=2,
                               class_weight="balanced", random_state=42, n_jobs=-1),
    )
    model.fit(X.iloc[train], y.iloc[train])

    pred = model.predict(X.iloc[test])
    prob = model.predict_proba(X.iloc[test])[:, 1]
    print(classification_report(y.iloc[test], pred,
                                target_names=["false positive", "planet"]))
    print("Confusion matrix:\n", confusion_matrix(y.iloc[test], pred))
    print(f"ROC AUC: {roc_auc_score(y.iloc[test], prob):.3f}")

    importance = pd.Series(model[-1].feature_importances_, index=FEATURES)
    print("\nMost useful measurements:\n", importance.sort_values(ascending=False).head(6))

    # The "finder": rank the objects nobody has settled yet.
    model.fit(X, y)
    candidates = df[df.koi_disposition == "CANDIDATE"].copy()
    candidates["planet_score"] = model.predict_proba(candidates[FEATURES])[:, 1]
    columns = ["kepoi_name", "planet_score", "koi_period", "koi_prad", "koi_teq"]
    ranked = candidates.sort_values("planet_score", ascending=False)[columns]
    ranked.to_csv("ranked_candidates.csv", index=False)
    joblib.dump(model, "model.joblib")
    print("\nTop 10 candidates:\n", ranked.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
