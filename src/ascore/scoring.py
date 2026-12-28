"""Score customers with a saved model. Nothing is learned here, only applied.

    pd_valid = score("lgbm_v1", valid)     one PD per customer, same index as the input
"""
import json

import numpy as np
import pandas as pd

from ascore.config import ROOT
from ascore.selection import apply_bins
from ascore.storage import load_model


def log_odds(p):
    """ln(PD / (1 - PD)): the scale Logistic Regression works on."""
    return np.log(p / (1 - p))


def to_woe(s, e):
    """Replace each value with the WOE of its bin. Bins and WOE were learned on train."""
    bins = [-np.inf, *e["bins"], np.inf] if e["type"] == "numeric" else e["bins"]
    # A bin with no WOE was never seen in train: 0 = average risk
    return apply_bins(s, bins).map(e["woe"]).astype(float).fillna(0)


def text_to_category(df):
    """LightGBM needs text as category. It then matches the groups to those it saw in train."""
    return df.astype({c: "category" for c in df if not pd.api.types.is_numeric_dtype(df[c])})


def pillar_woe(model, df):
    """Pillar model, first step: each sub-model gives a PD, and its bin gives the WOE. One column per pillar."""
    X, woe = text_to_category(df), {}
    for p, sub in model["pillars"].items():
        pillar_pd = pd.Series(sub.predict_proba(X[sub.feature_name_])[:, 1], index=df.index)
        woe[p] = to_woe(log_odds(pillar_pd), model["encoding"][p])
    return pd.DataFrame(woe)


def score(version, df):
    """PD of each customer, from a model saved with save_model."""
    model, record = load_model(version)
    X = df[record["features"]]

    if isinstance(model, dict):                # pillar model: sub-models, then WOE, then LogReg
        X, model = pillar_woe(model, X), model["meta"]
    elif hasattr(model, "booster_"):           # one LightGBM on raw values
        X = text_to_category(X)
    else:                                      # LogReg on WOE, with the encoding from notebook 03
        encoding = json.loads((ROOT / "configs" / "features.json").read_text(encoding="utf-8"))["encoding"]
        X = pd.DataFrame({f: to_woe(X[f], encoding[f]) for f in X})

    return pd.Series(model.predict_proba(X)[:, 1], index=df.index, name=version)
