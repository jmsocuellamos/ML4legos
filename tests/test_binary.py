import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

from ml4legos import (
    binary_class_weights,
    compare_models,
    cv_models,
    list_binary_metrics,
    list_binary_models,
    make_preprocessor,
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
    assert "etree" not in models.index
    metrics = set(list_binary_metrics().index)
    assert {"Recall", "AUC", "Specificity", "Brier", "Kappa", "NPV"} <= metrics
    assert not {"F2", "MCC", "G-Mean", "Youden", "Log Loss"} & metrics


def test_class_weights(data):
    _, y = data
    w = binary_class_weights(y)
    counts = y.value_counts()
    assert w[counts.index[0]] == 1.0
    assert w[counts.index[1]] == pytest.approx(counts.iloc[0] / counts.iloc[1])
    with pytest.raises(ValueError):
        binary_class_weights(pd.Series(["a", "b", "c"]))


def test_compare_models_training_sample(data):
    X, y = data
    res = compare_models(X, y, models=["lr", "nb", "svm_linear", "dt", "gbc"], seed=0, show=False)
    t = res.table
    assert res.sort == "Recall" and t["Recall"].is_monotonic_decreasing
    assert res.pos_label == "yes"  # la minoritaria
    assert t.loc["dt", "Accuracy"] == 1.0  # el árbol memoriza la muestra de entrenamiento
    assert np.isnan(t.loc["svm_linear", "Brier"])  # sin predict_proba
    assert res.weighting["nb"] == "priors" and res.weighting["gbc"] == "sample_weight"
    assert res.models["nb"].named_steps["model"].priors is None  # proporciones de la muestra
    assert set(np.unique(res.models["lr"].predict(X))) <= {0, 1}
    assert res.top(2) == list(t.index[:2])


def test_compare_models_selection(data):
    X, y = data
    res = compare_models(X, y, models=["lr", "rf"], sort="auc", metrics=["f1", "brier"],
                         seed=0, show=False)
    assert list(res.table.columns) == ["Model", "AUC", "F1", "Brier", "Time (s)"]
    assert res.table["AUC"].is_monotonic_decreasing
    w = compare_models(X, y, models=["lr"], seed=0, show=False)
    nw = compare_models(X, y, models=["lr"], seed=0, class_weight=False, show=False)
    assert w.table.loc["lr", "Recall"] >= nw.table.loc["lr", "Recall"]
    assert nw.class_weights is None


def test_cv_models(data):
    X, y = data
    res = cv_models(X, y, models=["lr", "rf", "nb"], seed=0, show=False)
    assert res.metric == "Recall"
    assert res.folds.shape == (3, 10)
    t = res.table
    assert list(t.columns) == ["Model", "Mean", "SD", "Lower", "Upper", "Folds", "Time (s)"]
    assert t["Mean"].is_monotonic_decreasing
    assert (t["Lower"] <= t["Mean"]).all() and (t["Mean"] <= t["Upper"]).all()
    assert (t["Upper"] <= 1).all() and (t["Folds"] == 10).all()
    assert res.figure is not None and res.figure.axes[0].get_xlabel() == "Recall"


def test_cv_models_from_comparison_and_lower_is_better(data):
    X, y = data
    comp = compare_models(X, y, models=["lr", "dt", "knn"], seed=0, show=False)
    res = cv_models(X, y, models=comp, metric="Brier", folds=4, seed=0, show=False, plot=False)
    assert set(res.table.index) == {"lr", "dt", "knn"}
    assert res.table["Mean"].is_monotonic_increasing  # menor es mejor
    assert res.folds.shape[1] == 4


def test_preprocessor_inside_each_fold():
    df = pd.DataFrame({"num": np.r_[np.arange(80.0), [np.nan] * 20],
                       "cat": ["a", "b"] * 50, "y": [0] * 75 + [1] * 25})
    X, y = df[["num", "cat"]], df["y"]
    with pytest.raises(ValueError, match="preprocessor"):
        cv_models(X, y, models=["lr"], show=False)
    res = cv_models(X, y, models=["lr"], preprocessor=make_preprocessor(X), folds=5,
                    seed=0, show=False, plot=False)
    assert res.table.loc["lr", "Folds"] == 5


def test_errors(data):
    X, y = data
    with pytest.raises(ValueError, match="Unknown"):
        compare_models(X, y, models=["nope"], show=False)
    with pytest.raises(ValueError, match="Unknown metric"):
        cv_models(X, y, metric="nope", show=False)
    with pytest.raises(ValueError, match="class weights"):
        compare_models(X, pd.Series(np.linspace(0, 1, 300)), class_weight=True, show=False)


def test_custom_metric(data):
    X, y = data
    register_binary_metric("FN rate", lambda yt, p: float(((yt == 1) & (p == 0)).sum() / (yt == 1).sum()),
                           greater_is_better=False, overwrite=True)
    res = cv_models(X, y, models=["lr"], metric="FN rate", folds=3, seed=0, show=False, plot=False)
    assert 0 <= res.table.loc["lr", "Mean"] <= 1


# --------------------------------------------------------------------------- multiclase
@pytest.fixture
def multi():
    X, y = make_classification(n_samples=400, n_features=8, n_informative=5, n_classes=3,
                               weights=[0.6, 0.3, 0.1], random_state=0)
    X = pd.DataFrame(X, columns=[f"x{i}" for i in range(8)])
    y = pd.Series(np.array(["a", "b", "c"])[y], name="target")
    return X, y


def test_class_weights_multiclass(multi):
    from ml4legos import class_weights

    _, y = multi
    w = class_weights(y)
    counts = y.value_counts()
    assert w[counts.index[0]] == 1.0
    for lab, n in counts.items():
        assert w[lab] == pytest.approx(counts.iloc[0] / n)


def test_compare_models_multiclass(multi):
    from ml4legos import list_multiclass_metrics

    X, y = multi
    res = compare_models(X, y, models=["lr", "lasso", "nb", "svm_linear", "rf", "hgb"],
                         seed=0, show=False)
    assert list(res.table.columns[1:-1]) == list(list_multiclass_metrics().index)
    assert res.classes == ["a", "b", "c"]
    assert res.sort == "Balanced Accuracy" and res.class_weights is None
    assert set(res.weighting) == {"none"}
    assert res.table["Balanced Accuracy"].is_monotonic_decreasing
    with pytest.raises(ValueError, match="multiclass"):
        compare_models(X, y, models=["lr"], class_weight=True, show=False)
    assert "lasso" in res.table.index  # liblinear se cambia a saga
    assert np.isnan(res.table.loc["svm_linear", "AUC"])
    # Recall macro = Balanced Accuracy
    assert np.allclose(res.table["Recall"], res.table["Balanced Accuracy"])
    assert set(np.unique(res.models["rf"].predict(X))) <= {0, 1, 2}
    with pytest.raises(ValueError, match="pos_label"):
        compare_models(X, y, pos_label="a", show=False)


def test_cv_models_multiclass(multi):
    X, y = multi
    res = cv_models(X, y, models=["ridge", "dt", "knn"], metric="roc_auc", folds=5,
                    seed=0, show=False)
    assert res.metric == "AUC" and res.folds.shape == (3, 5)
    assert (res.table["Upper"] <= 1).all()
    d = cv_models(X, y, models=["ridge"], folds=3, seed=0, show=False, plot=False)
    assert d.metric == "Balanced Accuracy" and d.class_weights is None
    b = cv_models(X, y, models=["ridge"], metric="Brier", folds=3, seed=0, show=False, plot=False)
    assert 0 <= b.table.loc["ridge", "Mean"] <= 2


# --------------------------------------------------------------------------- regresión
@pytest.fixture
def reg_data():
    from sklearn.datasets import make_regression

    X, y = make_regression(n_samples=200, n_features=5, noise=10, random_state=0)
    return pd.DataFrame(X, columns=[f"x{i}" for i in range(5)]), pd.Series(y + 500, name="y")


def test_regression_catalogs():
    from ml4legos import list_regression_metrics, list_regression_models

    models = list_regression_models()
    for mid in ["lr", "ridge", "lasso", "enet", "ransac", "knn", "svr_rbf", "dt", "rf", "gbr", "hgb"]:
        assert mid in models.index
    assert not {"lars", "llars", "omp", "br", "ard", "huber", "theilsen", "quantile", "poisson",
                "gamma"} & set(models.index)
    assert list(list_regression_metrics().index) == ["MAE", "MSE", "RMSE", "MAPE", "SMAPE", "R2",
                                                      "Adjusted R2"]


def test_compare_models_regression(reg_data):
    X, y = reg_data
    res = compare_models(X, y, models=["lr", "ridge", "dt", "knn"], seed=0, show=False)
    assert res.task == "regression" and res.sort == "SMAPE"
    assert res.table["SMAPE"].is_monotonic_increasing
    assert res.table.loc["dt", "R2"] == 1.0 and res.table.loc["dt", "SMAPE"] == 0.0
    # R2 ajustado con p = 5 predictoras y n = 200
    r2 = res.table.loc["lr", "R2"]
    assert res.table.loc["lr", "Adjusted R2"] == pytest.approx(1 - (1 - r2) * 199 / 194, abs=1e-4)
    sel = compare_models(X, y, models=["lr", "dt"], sort="neg_root_mean_squared_error",
                         metrics=["MAE"], show=False)
    assert sel.sort == "RMSE" and sel.table["RMSE"].is_monotonic_increasing
    assert list(sel.table.columns) == ["Model", "RMSE", "MAE", "Time (s)"]


def test_cv_models_regression(reg_data):
    X, y = reg_data
    res = cv_models(X, y, models=["lr", "dt", "knn"], seed=0, show=False)
    assert res.task == "regression" and res.metric == "SMAPE" and res.folds.shape == (3, 10)
    assert (res.table["Lower"] >= 0).all() and res.table["Mean"].is_monotonic_increasing
    a = cv_models(X, y, models=["lr"], metric="r2_ajustado", folds=3, seed=0, show=False, plot=False)
    assert a.metric == "Adjusted R2" and (a.table["Upper"] <= 1).all()
    r = cv_models(X, y, models=["lr", "dt"], metric="RMSE", folds=4, seed=0, show=False)
    assert r.table["Mean"].is_monotonic_increasing and (r.table["Lower"] >= 0).all()
    assert r.figure.axes[0].get_xlabel() == "RMSE"


def test_task_override():
    X = pd.DataFrame({"x": np.arange(100.0)})
    y = pd.Series(np.arange(100) % 3)  # números enteros con 3 valores: clasificación
    assert compare_models(X, y, models=["lr"], show=False).task == "multiclass"
    assert compare_models(X, y, models=["lr"], task="regression", show=False).task == "regression"


def test_header_shows_metric(data, reg_data, capsys):
    X, y = data
    compare_models(X, y, models=["lr"], show=True)
    assert "Metric: Recall" in capsys.readouterr().out
    Xr, yr = reg_data
    cv_models(Xr, yr, models=["lr"], folds=3, show=True, plot=False)
    assert "Metric: SMAPE" in capsys.readouterr().out
