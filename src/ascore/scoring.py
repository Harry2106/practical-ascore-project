"""Give customers a PD with a saved model. Nothing is learned here.

Example
    pd_valid = score("final_v1", valid)     one PD per customer, for example 0.08 = 8%

There are three kinds of model
    LightGBM        reads the features as they are
    LogReg on WOE   each value becomes the WOE of its bin, then LogReg
    Pillar model    5 LightGBM give 5 PDs, each PD becomes a WOE, then LogReg combines them
"""
import json

import numpy as np
import pandas as pd

from ascore.config import ROOT
from ascore.selection import apply_bins
from ascore.storage import load_model


# ---------- The main function ----------

def score(version, customers):
    """PD of each customer, from a model saved with save_model."""
    model, record = load_model(version)
    features = customers[record["features"]]    # only the features the model knows, in the same order

    if isinstance(model, dict):                 # the pillar model is saved as a dictionary of models
        inputs = pillar_woe(model, features)
        final_model = model["meta"]
    elif hasattr(model, "booster_"):            # only a LightGBM model has "booster_"
        inputs = text_to_category(features)
        final_model = model
    else:
        inputs = features_to_woe(features)
        final_model = model

    pd_score = final_model.predict_proba(inputs)[:, 1]    # column 0 = chance of good, column 1 = chance of bad
    return pd.Series(pd_score, index=customers.index, name=version)


# ---------- Prepare the inputs of each kind of model ----------

def pillar_woe(model, customers):
    """Pillar model: one WOE per pillar. PD of the pillar -> log-odds -> bin -> WOE."""
    customers = text_to_category(customers)
    woe = {}
    for pillar, pillar_model in model["pillars"].items():
        pillar_features = customers[pillar_model.feature_name_]
        pillar_pd = pillar_model.predict_proba(pillar_features)[:, 1]
        pillar_score = log_odds(pd.Series(pillar_pd, index=customers.index))
        woe[pillar] = to_woe(pillar_score, model["encoding"][pillar])
    return pd.DataFrame(woe)


def features_to_woe(customers):
    """LogReg on WOE: replace every feature with its WOE. The bins come from notebook 03."""
    path = ROOT / "configs" / "features.json"
    encoding = json.loads(path.read_text(encoding="utf-8"))["encoding"]

    woe = {}
    for feature in customers.columns:
        woe[feature] = to_woe(customers[feature], encoding[feature])
    return pd.DataFrame(woe)


def text_to_category(customers):
    """LightGBM cannot read plain text, so change text columns to the type "category"."""
    customers = customers.copy()
    for column in customers.columns:
        if not pd.api.types.is_numeric_dtype(customers[column]):
            customers[column] = customers[column].astype("category")
    return customers


# ---------- Small helpers ----------

def to_woe(values, encoding):
    """Replace each value with the WOE of its bin. Bins and WOE were learned on train.

    encoding = {"type": "numeric", "bins": [30, 45], "woe": {"1. <= 30": -0.4, ...}}
    """
    bins = encoding["bins"]
    if encoding["type"] == "numeric":
        bins = [-np.inf] + bins + [np.inf]    # so very low and very high values also get a bin

    woe = apply_bins(values, bins).map(encoding["woe"]).astype(float)
    return woe.fillna(0)    # a bin never seen in train: 0 = average risk


def log_odds(pd_score):
    """ln(PD / (1 - PD)): the scale Logistic Regression works on. PD 50% -> 0, PD 8% -> -2.4"""
    return np.log(pd_score / (1 - pd_score))
