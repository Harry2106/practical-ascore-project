"""Save and load every result in the right folder.

    save_table(df, "train")                     -> data/processed/train.parquet
    save_model(model, "lgbm_v1", features=...)  -> models/lgbm_v1/model.pkl + model.json
    save_figure(fig, "calibration")             -> reports/figures/calibration.png
    save_metrics({"gini": 0.54}, "lgbm_v1")     -> reports/metrics/lgbm_v1.json
"""
import json
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version

import joblib
import pandas as pd

from ascore.config import FIGURES, METRICS, MODELS, PROCESSED

LIBRARIES = ["scikit-learn", "lightgbm", "pandas", "numpy"]


# ---------- Tables ----------

def save_table(df, name):
    """Save a table in data/processed."""
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_table(name):
    """Load a table from data/processed."""
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


# ---------- Models ----------

def save_model(model, name, features, cat_features=(), metrics=None, note="", overwrite=False):
    """Save a model, and a record of the exact features it was trained on."""
    features = list(features)
    cat_features = list(cat_features)
    folder = MODELS / name

    # Check 1: the feature list has the same length as in training
    n_trained = getattr(model, "n_features_in_", len(features))    # some models do not store this number
    if n_trained != len(features):
        raise ValueError(f"The model was trained on {n_trained} variables, but the list has {len(features)}.")

    # Check 2: every text feature is also in the full list
    for feature in cat_features:
        if feature not in features:
            raise ValueError(f"{feature} is in cat_features, but not in features.")

    # Check 3: never replace an old version by accident
    if (folder / "model.pkl").exists() and not overwrite:
        raise FileExistsError(f"{name} already exists. Use a new name, such as lgbm_v2, or overwrite=True.")

    record = {
        "name": name,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "metrics": metrics or {},
        "n_features": len(features),
        "features": features,
        "cat_features": cat_features,
        "libraries": library_versions(),
    }

    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.pkl")
    write_json(record, folder / "model.json")
    return folder


def load_model(name):
    """Return two things: the model, and its record. record["features"] lists the inputs it needs."""
    folder = MODELS / name
    model = joblib.load(folder / "model.pkl")
    record = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    return model, record


# ---------- Charts and metrics ----------

def save_figure(fig, name):
    """Save a chart in reports/figures."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def save_metrics(metrics, name):
    """Save a dictionary of numbers in reports/metrics."""
    return write_json(metrics, METRICS / f"{name}.json")


# ---------- Small helpers used above ----------

def write_json(content, path):
    """Write a dictionary to a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(content, indent=2, ensure_ascii=False, default=to_plain_value)
    path.write_text(text + "\n", encoding="utf-8")
    return path


def to_plain_value(value):
    """JSON cannot store numpy numbers, so turn them into normal Python numbers."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def library_versions():
    """Version of each main library, so an old model can be loaded again later."""
    versions = {}
    for library in LIBRARIES:
        try:
            versions[library] = version(library)
        except PackageNotFoundError:
            pass    # not installed, so there is nothing to record
    return versions
