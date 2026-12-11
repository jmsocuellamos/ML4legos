import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from ml4legos import make_preprocessor, model_train, predict_pattern, predict_subject, variable_selection


@pytest.fixture
def binary():
    X, y = make_classification(n_samples=300, n_features=4, n_informative=2, n_redundant=0, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    rng = np.random.default_rng(0)
    X["flag"] = pd.Categorical(rng.choice(["no", "yes"], size=len(X)))
    X["color"] = pd.Categorical(rng.choice(["red", "green", "blue"], size=len(X)))
    return X, pd.Series(np.where(y == 1, "yes", "no"))


def test_predict_pattern_and_subject(binary):
    X, y = binary
    m = model_train(X, y, "lr", preprocessor=make_preprocessor(X), show=False)
    X_tr, X_te, y_te = X.iloc[:200], X.iloc[200:], y.iloc[200:]
    r = predict_pattern(m, X_te, X_tr)
    assert r.groups["n"].sum() == len(X_te)
    assert list(r.numeric.index) == ["x0", "x1", "x2", "x3"]
    assert "flag = yes" in r.factors.index and "color = red" in r.factors.index
    assert predict_pattern(m, X_te, X_tr, stat="mean", show=False).stat == "mean"
    s = predict_subject(m, X_te, X_tr, n=9, y_test=y_te)
    assert len(s.subjects) == 9 and s.percentiles.shape == (4, 9) and "Observed" in s.subjects
    assert set(s.subjects["Group"]) <= set(predict_pattern(m, X_te, X_tr, show=False).groups.index) | {
        "P(yes) in [0.00, 0.25)", "P(yes) in [0.25, 0.50)", "P(yes) in [0.50, 0.75)", "P(yes) in [0.75, 1.00]"}
    chosen = predict_subject(m, X_te, X_tr, subjects=list(X_te.index[:4]), show=False)
    assert list(chosen.subjects.index) == [f"Subject {i}" for i in X_te.index[:4]]


def test_pattern_multiclass_regression():
    X, y = make_classification(n_samples=240, n_features=4, n_informative=3, n_redundant=0, n_classes=3,
                               random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    y = pd.Series(np.array(["a", "b", "c"])[y])
    m = model_train(X, y, "rf", show=False)
    r = predict_pattern(m, X, X, show=False)
    assert all(g.startswith("Predicted") for g in r.groups.index)
    r.plot()
    predict_subject(m, X, X, n=4, show=False).plot()
    Xr, yr = make_regression(n_samples=200, n_features=4, random_state=0)
    Xr = pd.DataFrame(Xr, columns=[f"x{i}" for i in range(4)])
    yr = pd.Series(yr + 500)
    mr = model_train(Xr, yr, "ridge", show=False)
    r = predict_pattern(mr, Xr, Xr, y_train=yr, show=False)
    assert len(r.groups) == 4 and len(r.factors) == 0
    r.plot()


def test_selection_model(binary):
    X, y = binary
    m = model_train(X, y, "lr", preprocessor=make_preprocessor(X), show=False)
    sel = variable_selection(m, X, y, min_features=5, folds=3, show=False)
    r = predict_pattern(sel, X.iloc[200:], X.iloc[:200], show=False)
    assert set(r.numeric.index) | {f.split(" = ")[0] for f in r.factors.index} == set(sel.selected)
    assert "selected predictors" in r._title
    s = predict_subject(sel.model, X.iloc[200:], X.iloc[:200], n=3, show=False)
    assert set(s.percentiles.index) <= set(sel.selected)
