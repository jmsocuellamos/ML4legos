import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

pytest.importorskip("shap")

from ml4legos import (
    list_importance_models,
    list_shap_models,
    make_preprocessor,
    model_ensemble,
    model_train,
    shapley_values,
    variable_importance,
    variable_selection,
)


@pytest.fixture
def binary():
    X, y = make_classification(n_samples=300, n_features=5, n_informative=2, n_redundant=0,
                               weights=[0.75], shuffle=False, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    rng = np.random.default_rng(0)
    X["color"] = pd.Categorical(rng.choice(["red", "green", "blue"], size=len(X)))
    return X, pd.Series(np.where(y == 1, "yes", "no"))


def test_lists():
    assert list_importance_models().loc["knn", "Available"] == "No"
    shap_list = list_shap_models("classification")
    assert shap_list.loc["rf", "Explainer"].startswith("Tree")
    assert shap_list.loc["knn", "Explainer"] == "Permutation"
    assert "voting / stacking" in shap_list.index
    assert list_shap_models("regression").loc["ridge", "Output"] == "prediction"


def test_variable_importance(binary):
    X, y = binary
    m = model_train(X, y, "rf", preprocessor=make_preprocessor(X), show=False)
    r = variable_importance(m)
    assert set(r.table.index) == set(X.columns)
    assert r.table.loc["color", "Columns"] == 2
    assert abs(r.table["Relative (%)"].sum() - 100) < 1e-2
    assert r.table.index[0] in ("x0", "x1")
    assert r.table["Importance"].is_monotonic_decreasing
    lin = variable_importance(model_train(X, y, "lr", preprocessor=make_preprocessor(X), show=False), show=False)
    assert "Coefficient" in lin.detail.columns
    with pytest.raises(ValueError, match="shapley_values"):
        variable_importance(model_train(X, y, "knn", preprocessor=make_preprocessor(X), show=False))
    # también con el resultado de variable_selection
    sel = variable_selection(m, X, y, folds=3, show=False)
    assert set(variable_importance(sel, show=False).table.index) == set(sel.selected)


@pytest.mark.parametrize("mid,explainer", [("gbc", "tree"), ("lr", "permutation"), ("knn", "permutation")])
def test_shap_binary_additivity(binary, mid, explainer):
    X, y = binary
    m = model_train(X, y, mid, preprocessor=make_preprocessor(X), show=False)
    s = shapley_values(m, X, n_samples=30, background=20, show=(mid == "gbc"))
    assert s.explainer == explainer
    assert list(s.values.columns) == list(X.columns)
    pred = m.predict_proba(s.data)["yes"].to_numpy()
    np.testing.assert_allclose(s.base_value + s.values.sum(axis=1).to_numpy(), pred, atol=0.02)
    s.plot_summary(); s.plot_dependence("x0"); s.plot_dependence("color"); s.plot_observation(0)


def test_shap_multiclass_regression_ensemble():
    X, y = make_classification(n_samples=240, n_features=4, n_informative=3, n_redundant=0,
                               n_classes=3, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(4)])
    y = pd.Series(np.array(["a", "b", "c"])[y])
    s = shapley_values(model_train(X, y, "rf", show=False), X, n_samples=20, background=10,
                       class_="b", show=False)
    assert set(s.all_values) == {"a", "b", "c"} and s.output == "probability of b"
    s.plot_summary(class_="c")
    Xr, yr = make_regression(n_samples=200, n_features=4, noise=5, random_state=0)
    Xr = pd.DataFrame(Xr, columns=[f"x{i}" for i in range(4)])
    yr = pd.Series(yr + 500)
    m = model_train(Xr, yr, "ridge", show=False)
    s = shapley_values(m, Xr, n_samples=20, background=10, show=False)
    np.testing.assert_allclose(s.base_value + s.values.sum(axis=1).to_numpy(), m.predict(s.data), rtol=1e-6)
    ens = model_ensemble(["ridge", "dt"], Xr, yr, show=False)
    s = shapley_values(ens, Xr, n_samples=10, background=10, show=False)
    assert s.explainer == "permutation"
