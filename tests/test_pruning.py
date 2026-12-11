import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ml4legos import make_preprocessor, model_train, optimize_model, prune_tree
from ml4legos.pruning import _PrunedPredictor, _collapse_alphas, _subtree_size


@pytest.fixture
def binary():
    X, y = make_classification(n_samples=400, n_features=5, n_informative=3, flip_y=0.1, random_state=1)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    X["color"] = pd.Categorical(np.random.default_rng(0).choice(["red", "green", "blue"], size=len(X)))
    return X, pd.Series(np.where(y == 1, "yes", "no"))


def test_prune_binary(binary):
    X, y = binary
    m = model_train(X, y, "dt", preprocessor=make_preprocessor(X), show=False)
    r = prune_tree(m, X, y, metric="AUC", folds=5, show=True)
    t = r.table
    assert t["Alpha"].is_monotonic_increasing and t["Leaves"].is_monotonic_decreasing
    assert t["Leaves"].iloc[-1] == 1
    best = t.loc[t["Alpha"] == r.alpha_best].iloc[0]
    one = t.loc[t["Alpha"] == r.alpha_1se].iloc[0]
    assert best["Mean"] == t["Mean"].max()
    assert r.alpha_1se >= r.alpha_best and one["Mean"] >= best["Mean"] - best["SE"] - 1e-9
    assert r.model is r.model_best
    assert r.model_1se.pipeline[-1].get_n_leaves() == one["Leaves"]
    assert set(r.model.predict(X.head(5))) <= {"yes", "no"}
    r.plot(), r.plot_path(), r.plot_tree("one_se")
    r2 = prune_tree(m, X, y, rule="one_se", folds=5, max_alphas=10, show=False)
    assert r2.model is r2.model_1se and len(r2.table) <= 12


def test_prune_multiclass_regression_and_optimized():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=4, n_classes=3, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    m = model_train(X, y, "dt", show=False)
    r = prune_tree(m, X, y, folds=4, show=False)
    assert r.metric == "Balanced Accuracy" and len(r.comparison) == 3
    Xr, yr = make_regression(n_samples=300, n_features=4, noise=20, random_state=0)
    Xr = pd.DataFrame(Xr, columns=list("abcd"))
    mr = model_train(Xr, yr, "dt", task="regression", show=False)
    rr = prune_tree(mr, Xr, yr, folds=4, show=False)
    assert rr.metric == "SMAPE" and not rr.greater_is_better
    assert rr.table["Mean"].min() == rr.table.loc[rr.table["Alpha"] == rr.alpha_best, "Mean"].iloc[0]
    opt = optimize_model(m, X, y, n_iter=5, folds=3, show=False)
    ro = prune_tree(opt, X, y, folds=4, show=False)
    assert "original" in ro.comparison.index  # el optimizado tiene pre-poda: se compara con T0


def test_not_a_tree(binary):
    X, y = binary
    m = model_train(X, y, "lr", preprocessor=make_preprocessor(X), show=False)
    with pytest.raises(ValueError, match="árboles de decisión"):
        prune_tree(m, X, y, show=False)


@pytest.mark.parametrize("cls", [DecisionTreeClassifier, DecisionTreeRegressor])
def test_fast_pruning_matches_sklearn(cls):
    if cls is DecisionTreeClassifier:
        X, y = make_classification(n_samples=500, n_features=6, flip_y=0.2, random_state=3)
    else:
        X, y = make_regression(n_samples=500, n_features=6, noise=30, random_state=3)
    full = cls(random_state=0).fit(X[:400], y[:400])
    alphas = cls(random_state=0).cost_complexity_pruning_path(X[:400], y[:400]).ccp_alphas
    pp = _PrunedPredictor(full, X[400:])
    astar = _collapse_alphas(full)
    for a in alphas[:: max(1, len(alphas) // 15)]:
        a = float(a) * (1 + 1e-6)
        ref = cls(random_state=0, ccp_alpha=a).fit(X[:400], y[:400])
        assert np.allclose(ref.predict(X[400:]), pp.for_alpha(a).predict())
        assert _subtree_size(full, astar, a) == (ref.get_n_leaves(), ref.get_depth())
