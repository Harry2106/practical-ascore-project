"""Save every result in the right place, with the right record.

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


def _plain(x):
    """Turn numpy numbers into normal ones, so JSON can store them."""
    return x.item() if hasattr(x, "item") else str(x)


def _write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_plain) + "\n", encoding="utf-8")
    return path


def _versions():
    out = {}
    for p in ["scikit-learn", "lightgbm", "pandas", "numpy"]:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            pass
    return out


def save_table(df, name):
    PROCESSED.mkdir(parents=True, exist_ok=True)
    path = PROCESSED / f"{name}.parquet"
    df.to_parquet(path, index=False)
    return path


def load_table(name):
    return pd.read_parquet(PROCESSED / f"{name}.parquet")


def save_model(model, name, features, cat_features=(), metrics=None, note="", overwrite=False):
    """Save a model together with the exact variables it was trained on."""
    features, cat_features = list(features), list(cat_features)
    n = getattr(model, "n_features_in_", len(features))
    if n != len(features):
        raise ValueError(f"The model was trained on {n} variables, but the list has {len(features)}.")
    if not set(cat_features) <= set(features):
        raise ValueError("cat_features must all be in features.")
    folder = MODELS / name
    if (folder / "model.pkl").exists() and not overwrite:
        raise FileExistsError(f"{name} already exists. Use a new name, such as lgbm_v2, or overwrite=True.")
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / "model.pkl")
    _write_json({
        "name": name,
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "note": note,
        "metrics": metrics or {},
        "n_features": len(features),
        "features": features,
        "cat_features": cat_features,
        "libraries": _versions(),
    }, folder / "model.json")
    return folder


def load_model(name):
    """Return the model and its record. Use record["features"] to score."""
    folder = MODELS / name
    record = json.loads((folder / "model.json").read_text(encoding="utf-8"))
    return joblib.load(folder / "model.pkl"), record


def save_figure(fig, name):
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    return path


def save_metrics(metrics, name):
    return _write_json(metrics, METRICS / f"{name}.json")
