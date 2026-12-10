import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier

from ml4legos import (
    list_search_spaces,
    make_preprocessor,
    model_ensemble,
    model_train,
    optimize_model,
    search_space,
)


@pytest.fixture
def binary():
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.8], random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    return X, pd.Series(np.where(y == 1, "yes", "no"))


@pytest.fixture
def multi():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4, n_classes=3, random_state=0)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(6)]), pd.Series(np.array(["a", "b", "c"])[y])


@pytest.fixture
def reg():
    X, y = make_regression(n_samples=200, n_features=5, noise=10, random_state=0)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(5)]), pd.Series(y + 500)




def test_search_space_and_list():
    assert "C" in search_space("ridge")
    assert "alpha" in search_space("ridge", "regression")
    with pytest.raises(ValueError, match="sin penalizar"):
        search_space("lr")
    t = list_search_spaces()
    assert {"Hyperparameter", "Range", "Type", "Scale", "Grid values", "n"} <= set(t.columns)
    # rejilla de 5 valores en los intervalos numéricos
    num = t[t["Type"] != "cat"]
    assert (num["n"] >= 4).all() and (num["n"] <= 5).all()


def test_grid_binary_with_weights(binary):
    X, y = binary
    m = model_train(X, y, "ridge", seed=0, show=False)
    o = optimize_model(m, X, y, method="grid", grid_points=4, folds=3, show=False)
    assert list(o.table.index) == ["base", "optimized"]
    assert len(o.search) == 4 and set(o.params) == {"C"}
    assert o.model.class_weights == m.class_weights
    assert o.model.pipeline.named_steps["model"].C == o.params["C"]
    # el mismo modelo se puede volver a entrenar con model_train(params=)
    m2 = model_train(X, y, "ridge", seed=0, params=o.params, show=False)
    assert np.allclose(m2.pipeline.predict_proba(X), o.model.pipeline.predict_proba(X))
    st = o.search_table()
    assert list(st.columns) == ["Model", "Recall", "SD", "Hyperparameters"]
    assert st["Recall"].is_monotonic_decreasing and st.index[0] == 1
    assert "C=" in st["Hyperparameters"].iloc[0]
    assert len(o.search_table(2)) == 2


def test_random_multiclass_custom_space(multi):
    X, y = multi
    m = model_train(X, y, "rf", seed=0, show=False)
    o = optimize_model(m, X, y, params={"n_estimators": (10, 40), "max_depth": [2, 4, None]},
                       n_iter=4, folds=3, show=False)
    assert o.metric == "Balanced Accuracy" and len(o.search) == 4
    assert list(o.hyperparameters.columns) == ["Base", "Optimized"]


def test_bayes_and_halving_regression(reg):
    X, y = reg
    m = model_train(X, y, "ridge", seed=0, show=False)
    o = optimize_model(m, X, y, method="bayes", n_iter=5, folds=3, metric="RMSE", show=False)
    assert o.metric == "RMSE" and len(o.search) == 5
    assert o.improved == (o.table.loc["optimized", "Mean"] < o.table.loc["base", "Mean"])
    assert o.search_table()["RMSE"].is_monotonic_increasing  # error: de menor a mayor
    h = optimize_model(m, X, y, method="halving", n_iter=6, folds=3, show=False)
    assert "Round" in h.search.columns


def test_preprocessor_and_sample_weight():
    df = pd.DataFrame({"num": np.r_[np.arange(80.0), [np.nan] * 20], "cat": ["a", "b"] * 50,
                       "y": [0] * 70 + [1] * 30})
    X, y = df[["num", "cat"]], df["y"]
    m = model_train(X, y, "ada", preprocessor=make_preprocessor(X), seed=0, show=False)
    assert m.weighting == "sample_weight"
    o = optimize_model(m, X, y, n_iter=3, folds=3, show=False)
    assert "preprocessor" in o.model.pipeline.named_steps


def test_errors(binary):
    X, y = binary
    m = model_train(X, y, "ridge", show=False)
    with pytest.raises(ValueError, match="desconocidos"):
        optimize_model(m, X, y, params={"nope": [1, 2]}, show=False)
    with pytest.raises(ValueError, match="method"):
        optimize_model(m, X, y, method="foo", show=False)
    custom = model_train(X, y, RandomForestClassifier(n_estimators=10), show=False)
    with pytest.raises(ValueError, match="params="):
        optimize_model(custom, X, y, show=False)
    ens = model_ensemble([m, "dt"], X, y, show=False)
    o = optimize_model(ens, X, y, params={"dt__model__max_depth": [2, 3]}, method="grid", folds=3,
                       show=False)
    assert set(o.params) == {"dt__model__max_depth"}


def test_reproducible(binary):
    X, y = binary
    m = model_train(X, y, "rf", show=False)  # semilla 42 por defecto
    space = {"n_estimators": (10, 30), "max_depth": (2, 6)}
    for method in ("random", "bayes"):
        a = optimize_model(m, X, y, method=method, params=space, n_iter=4, folds=3, show=False)
        b = optimize_model(m, X, y, method=method, params=space, n_iter=4, folds=3, show=False)
        assert a.params == b.params
        pd.testing.assert_frame_equal(a.table.drop(columns="Time (s)"), b.table.drop(columns="Time (s)"))
