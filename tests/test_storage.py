import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from ascore import storage


@pytest.fixture
def fitted(tmp_path, monkeypatch):
    monkeypatch.setattr(storage, "MODELS", tmp_path)
    X = pd.DataFrame({"a": [0, 1, 2, 3], "b": [1, 0, 1, 0]})
    return LogisticRegression().fit(X, [0, 0, 1, 1]), X


def test_model_round_trip(fitted):
    model, X = fitted
    storage.save_model(model, "lr_v1", features=["a", "b"], metrics={"gini": np.float64(0.5)})
    loaded, record = storage.load_model("lr_v1")
    assert np.allclose(loaded.predict_proba(X[record["features"]]), model.predict_proba(X))
    assert record["metrics"]["gini"] == 0.5


def test_wrong_variable_list_is_refused(fitted):
    with pytest.raises(ValueError):
        storage.save_model(fitted[0], "lr_v1", features=["a"])


def test_old_version_is_not_overwritten(fitted):
    storage.save_model(fitted[0], "lr_v1", features=["a", "b"])
    with pytest.raises(FileExistsError):
        storage.save_model(fitted[0], "lr_v1", features=["a", "b"])
