import json

import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ascore import scoring, storage

ENCODING = {
    "A_num": {"type": "numeric", "bins": [10.0], "woe": {"1. <= 10": -0.5, "2. > 10": 0.7, "Missing": 0.2}},
    "B_text": {"type": "categorical", "bins": ["x", "y"], "woe": {"x": 0.3, "y": -0.4}},
}
PD_ENCODING = {"type": "numeric", "bins": [0.0], "woe": {"1. <= 0": 0.6, "2. > 0": -0.6}}


@pytest.fixture
def data(tmp_path, monkeypatch):
    """Three small saved models: one LightGBM, one pillar model, one LogReg on WOE."""
    monkeypatch.setattr(storage, "MODELS", tmp_path)
    monkeypatch.setattr(scoring, "ROOT", tmp_path)
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "features.json").write_text(json.dumps({"encoding": ENCODING}))

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"A_num": rng.uniform(0, 20, 2000), "B_text": rng.choice(["x", "y", "z"], 2000)})
    y = (rng.random(2000) < np.where(df["B_text"] == "z", 0.7, 0.2)).astype(int)
    features, X = ["A_num", "B_text"], df.astype({"B_text": "category"})

    def fit(cols):
        return lgb.LGBMClassifier(n_estimators=10, verbose=-1).fit(X[cols], y)

    storage.save_model(fit(features), "lgbm", features, ["B_text"])
    woe = pd.DataFrame({f: scoring.to_woe(df[f], ENCODING[f]) for f in features})
    storage.save_model(LogisticRegression().fit(woe, y), "lr", features)
    meta = LogisticRegression().fit(pd.DataFrame({"A": [0.6, -0.6], "B": [0.6, -0.6]}), [0, 1])
    storage.save_model({"pillars": {"A": fit(["A_num"]), "B": fit(["B_text"])},
                        "encoding": {"A": PD_ENCODING, "B": PD_ENCODING}, "meta": meta}, "pillar", features, ["B_text"])
    return df


def test_woe_of_known_missing_and_new_values():
    assert scoring.to_woe(pd.Series([5, 15, np.nan]), ENCODING["A_num"]).tolist() == [-0.5, 0.7, 0.2]
    assert scoring.to_woe(pd.Series(["x", "never seen"]), ENCODING["B_text"]).tolist() == [0.3, 0]


@pytest.mark.parametrize("version", ["lgbm", "pillar", "lr"])
def test_a_customer_gets_the_same_pd_alone_or_in_a_group(data, version):
    # Alone, a customer has only one text group. The model must still read it as the right one
    together = scoring.score(version, data)
    alone = pd.concat([scoring.score(version, data.iloc[[i]]) for i in range(10)])
    pd.testing.assert_series_equal(alone, together.iloc[:10])


@pytest.mark.parametrize("version", ["lgbm", "pillar", "lr"])
def test_extra_columns_order_and_target_do_not_matter(data, version):
    other = data[["B_text", "A_num"]].assign(TARGET=1)
    pd.testing.assert_series_equal(scoring.score(version, other), scoring.score(version, data))


def test_a_missing_feature_is_refused(data):
    with pytest.raises(KeyError):
        scoring.score("lgbm", data.drop(columns="A_num"))
