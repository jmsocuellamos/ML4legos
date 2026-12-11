import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from ml4legos import make_preprocessor, model_train, prediction_radar, what_if_profiles


@pytest.fixture
def binary():
    X, y = make_classification(n_samples=300, n_features=4, n_informative=2, n_redundant=0, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    rng = np.random.default_rng(0)
    X["flag"] = pd.Categorical(rng.choice(["no", "yes"], size=len(X)))
    X["color"] = pd.Categorical(rng.choice(["red", "green", "blue"], size=len(X)))
    return X, pd.Series(np.where(y == 1, "yes", "no"))


def test_radar_binary(binary):
    X, y = binary
    m = model_train(X, y, "lr", preprocessor=make_preprocessor(X), show=False)
    r = prediction_radar(m, X, subjects=X, show=True)
    assert "flag = yes (%)" in r.table.index and not any("color" in i for i in r.table.index)
    assert r.groups["n"].sum() == len(X)
    assert len(r.subjects) == 5 and set(r.subjects["Group"]) <= set(r.groups.index)
    assert all(s in r.table for s in r.subjects.index)
    one = prediction_radar(m, X, subjects=X.iloc[0], show=False)
    assert list(one.subjects.index) == ["Subject"]
    r2 = prediction_radar(m, X, predictors=["x0", "x1", "color"], bins=[0, 0.5, 1], show=False)
    assert len(r2.groups) == 2 and "color = red (%)" in r2.table.index


def test_radar_multiclass_regression():
    X, y = make_classification(n_samples=240, n_features=4, n_informative=3, n_redundant=0, n_classes=3,
                               random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    y = pd.Series(np.array(["a", "b", "c"])[y])
    r = prediction_radar(model_train(X, y, "rf", show=False), X, subjects=X, n_subjects=3, show=False)
    assert len(r.subjects) == 3; r.plot()
    assert all(g.startswith("Predicted") for g in r.groups.index)
    Xr, yr = make_regression(n_samples=200, n_features=4, random_state=0)
    Xr = pd.DataFrame(Xr, columns=[f"x{i}" for i in range(4)])
    r = prediction_radar(model_train(Xr, pd.Series(yr + 500), "ridge", show=False), Xr, show=False)
    assert len(r.groups) == 4
    r.plot()


def test_what_if(binary):
    X, y = binary
    m = model_train(X, y, "gbc", preprocessor=make_preprocessor(X), show=False)
    w = what_if_profiles(m, X, subject=X.iloc[0].to_dict(), predictors=["x0", "x1", "color"], show=True)
    assert list(w.fixed.columns) == ["P25", "P50", "P75", "Subject"]
    assert w.fixed.loc["x0", "P25"] < w.fixed.loc["x0", "P75"]
    assert set(w.curves["Scenario"]) == {"P25", "P50", "P75", "Subject"}
    assert w.curves[w.output].between(0, 1).all()
    w2 = what_if_profiles(m, X, fixed={"flag": "yes"}, show=False)
    assert (w2.fixed.loc["flag"] == "yes").all() and set(w2.curves["Predictor"]) == {"x0", "x1", "x2", "x3"}
