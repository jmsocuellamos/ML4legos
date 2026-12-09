import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from ml4legos import (
    binary_class_weights,
    compare_binary_models,
    list_binary_metrics,
    list_binary_models,
    register_binary_metric,
)


@pytest.fixture
def data():
    X, y = make_classification(n_samples=300, n_features=6, weights=[0.8], random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(6)])
    y = pd.Series(np.where(y == 1, "yes", "no"), name="target")
    return X, y


def test_catalogs():
    models = list_binary_models()
    for mid in ["lr", "ridge", "lasso", "enet", "lda", "qda", "nb", "knn", "svm_linear",
                "svm_rbf", "dt", "rf", "et", "gbc", "hgb", "ada"]:
        assert mid in models.index
    metrics = list_binary_metrics()
    assert {"Recall", "AUC", "MCC", "Specificity", "Brier"} <= set(metrics.index)


def test_class_weights(data):
    _, y = data
    w = binary_class_weights(y)
    counts = y.value_counts()
    assert w[counts.index[0]] == 1.0
    assert w[counts.index[1]] == pytest.approx(counts.iloc[0] / counts.iloc[1])
    with pytest.raises(ValueError):
        binary_class_weights(pd.Series(["a", "b", "c"]))


def test_compare_table_and_sorting(data):
    X, y = data
    res = compare_binary_models(X, y, models=["lr", "nb", "svm_linear", "dt", "gbc"],
                                metrics=["roc_auc", "f1", "brier"], seed=0, show=False)
    t = res.table
    assert res.sort == "Recall"
    assert list(t.columns) == ["Model", "Recall", "AUC", "F1", "Brier", "Time (s)"]
    assert t["Recall"].is_monotonic_decreasing
    assert res.pos_label == "yes"  # la minoritaria
    assert np.isnan(t.loc["svm_linear", "Brier"])  # sin predict_proba
    assert len(res.folds) == 5 * 5
    assert res.weighting["nb"] == "priors" and res.weighting["gbc"] == "sample_weight"
    assert res.figure is not None


def test_summary_ci_and_folds(data):
    X, y = data
    res = compare_binary_models(X, y, models=["lr", "rf"], folds=4, sort="Log Loss",
                                seed=0, show=False, plot=False)
    s = res.summary()
    assert s["Mean"].is_monotonic_increasing  # menor es mejor
    assert (s["Lower"] <= s["Mean"]).all() and (s["Mean"] <= s["Upper"]).all()
    assert (s["Folds"] == 4).all()
    r = res.summary("recall")
    assert (r["Upper"] <= 1).all() and (r["Lower"] >= 0).all()
    fig = res.plot("AUC")
    assert fig.axes[0].get_xlabel() == "AUC"


def test_weights_change_results(data):
    X, y = data
    w = compare_binary_models(X, y, models=["lr"], seed=0, show=False, plot=False)
    nw = compare_binary_models(X, y, models=["lr"], seed=0, class_weight=False,
                               show=False, plot=False)
    assert w.table.loc["lr", "Recall"] >= nw.table.loc["lr", "Recall"]
    assert nw.class_weights is None


def test_fit_and_errors(data):
    X, y = data
    res = compare_binary_models(X, y, models=["lr", "rf"], seed=0, show=False, plot=False)
    model = res.fit()
    assert set(np.unique(model.predict(X))) <= {0, 1}
    with pytest.raises(ValueError, match="desconocid"):
        compare_binary_models(X, y, models=["nope"], show=False)
    with pytest.raises(ValueError, match="Métrica"):
        compare_binary_models(X, y, sort="nope", show=False)


def test_custom_metric(data):
    X, y = data
    register_binary_metric("FN rate", lambda yt, p: float(((yt == 1) & (p == 0)).sum() / (yt == 1).sum()),
                           greater_is_better=False, overwrite=True)
    res = compare_binary_models(X, y, models=["lr"], metrics=["FN rate"], sort="FN rate",
                                seed=0, show=False, plot=False)
    assert 0 <= res.table.loc["lr", "FN rate"] <= 1
    assert list(res.table.columns) == ["Model", "FN rate", "Time (s)"]


def test_preprocessor_inside_cv():
    from ml4legos import make_preprocessor

    df = pd.DataFrame({"num": np.r_[np.arange(80.0), [np.nan] * 20],
                       "cat": ["a", "b"] * 50,
                       "y": [0] * 75 + [1] * 25})
    X, y = df[["num", "cat"]], df["y"]
    res = compare_binary_models(X, y, models=["lr"], preprocessor=make_preprocessor(X),
                                seed=0, show=False, plot=False)
    assert "preprocessor" in res.pipelines["lr"].named_steps
