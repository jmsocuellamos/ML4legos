import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression

from ml4legos import (
    cv_models,
    list_selection_models,
    make_preprocessor,
    model_ensemble,
    model_train,
    optimize_model,
    predict_model,
    variable_selection,
)


@pytest.fixture
def binary():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=2, n_redundant=0,
                               weights=[0.75], shuffle=False, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    rng = np.random.default_rng(0)
    X["color"] = pd.Categorical(rng.choice(["red", "green", "blue"], size=len(X)))
    return X, pd.Series(np.where(y == 1, "yes", "no"))


def test_list_selection_models():
    clf = list_selection_models("classification")
    assert clf.loc["lr", "RFE"] == "Yes" and clf.loc["rf", "RFE"] == "Yes"
    assert clf.loc["knn", "RFE"] == "No" and clf.loc["svm_rbf", "RFE"] == "No"
    reg = list_selection_models("regression")
    assert reg.loc["ransac", "RFE"] == "Yes" and reg.loc["hgb", "RFE"] == "No"


def test_binary_selection_with_factor(binary):
    X, y = binary
    m = model_train(X, y, "ridge", preprocessor=make_preprocessor(X), show=False)
    r = variable_selection(m, X, y, folds=5, show=True)
    assert set(r.ranking.index) == set(X.columns)  # el factor entra o sale entero
    assert r.table["N"].tolist() == list(range(1, 8))
    assert (r.table["Selected"] == "*").sum() == 1
    assert r.selected == list(r.ranking.index[: r.n_selected])
    assert {"x0", "x1"} <= set(r.ranking.index[:3])  # las informativas son las más relevantes
    assert list(r.comparison.index) == ["all", "selected"]
    assert r.comparison.loc["all", "Predictors"] == 7
    # el modelo admite el conjunto completo y predice con las seleccionadas
    pred = predict_model(r.model, X, y, show=False)
    assert len(pred.predictions) == len(X)
    assert list(r.model.pipeline.feature_names_in_) == r.selected
    # y sirve en cv_models y optimize_model
    cv = cv_models(X, y, models=[m, r.model], folds=3, show=False)
    assert len(cv.table) == 2
    o = optimize_model(r.model, X, y, n_iter=3, folds=3, show=False)
    assert o.model.pipeline.named_steps["select"].columns == r.selected
    r.plot()


def test_rules_and_reproducibility(binary):
    X, y = binary
    m = model_train(X, y, "rf", preprocessor=make_preprocessor(X), show=False)
    a = variable_selection(m, X, y, metric="AUC", folds=4, show=False)
    b = variable_selection(m, X, y, metric="AUC", folds=4, show=False)
    pd.testing.assert_frame_equal(a.table, b.table)
    c = variable_selection(m, X, y, metric="AUC", folds=4, rule="one_se", show=False)
    assert c.n_selected <= a.n_selected


def test_multiclass_and_regression():
    X, y = make_classification(n_samples=300, n_features=6, n_informative=3, n_redundant=0,
                               n_classes=3, shuffle=False, random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    y = pd.Series(np.array(["a", "b", "c"])[y])
    r = variable_selection(model_train(X, y, "lda", show=False), X, y, folds=4, show=False)
    assert r.metric == "Balanced Accuracy" and r.n_selected >= 1
    Xr, yr = make_regression(n_samples=200, n_features=5, n_informative=2, noise=5, random_state=0)
    Xr = pd.DataFrame(Xr, columns=[f"x{i}" for i in range(5)])
    yr = pd.Series(yr + 500)
    r = variable_selection(model_train(Xr, yr, "ridge", show=False), Xr, yr, folds=4, show=False)
    assert r.metric == "SMAPE"
    assert len(r.model.predict(Xr)) == len(Xr)


def test_not_available(binary):
    X, y = binary
    prep = make_preprocessor(X)
    with pytest.raises(ValueError, match="does not support RFE"):
        variable_selection(model_train(X, y, "knn", preprocessor=prep, show=False), X, y)
    ens = model_ensemble(["lr", "dt"], X, y, preprocessor=prep, show=False)
    with pytest.raises(ValueError, match="ensembles"):
        variable_selection(ens, X, y)
