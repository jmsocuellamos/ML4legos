import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier

from ml4legos import (
    evaluate_predict,
    make_preprocessor,
    model_ensemble,
    model_train,
    optimize_model,
    predict_model,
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




def _split(X, y, n=200):
    return X.iloc[:n], y.iloc[:n], X.iloc[n:], y.iloc[n:]


def test_predict_binary_test_and_profile(binary):
    X, y = binary
    Xtr, ytr, Xte, yte = _split(X, y)
    m = model_train(Xtr, ytr, "ridge", show=False)
    p = predict_model(m, Xte, yte, show=False)
    assert list(p.metrics.index) == ["Train", "Test", "Difference (Test - Train)"]
    assert set(p.predictions["Prediction"]) <= {"yes", "no"}
    assert {"Observed", "Prob no", "Prob yes"} <= set(p.predictions.columns)
    one = predict_model(m, Xte.iloc[0].to_dict(), show=False)
    assert len(one.predictions) == 1 and one.metrics is None
    # umbral: Train y Test con el mismo umbral si se da la muestra de entrenamiento
    t = predict_model(m, Xte, yte, threshold=0.7, X_train=Xtr, y_train=ytr, show=False)
    assert t.metrics.loc["Train", "Recall"] <= p.metrics.loc["Train", "Recall"]


def test_predict_errors(binary):
    X, y = binary
    m = model_train(X, y, "ridge", show=False)
    with pytest.raises(ValueError, match="Missing columns"):
        predict_model(m, X.drop(columns="x0"), show=False)
    with pytest.raises(ValueError, match="unknown to the model"):
        predict_model(m, X.iloc[:3], ["yes", "no", "maybe"], show=False)
    with pytest.raises(ValueError, match="threshold"):
        predict_model(m, X, threshold=1.5, show=False)


def test_evaluate_binary_optimized_and_ensemble(binary):
    X, y = binary
    Xtr, ytr, Xte, yte = _split(X, y)
    m = model_train(Xtr, ytr, "ridge", show=False)
    opt = optimize_model(m, Xtr, ytr, n_iter=3, folds=3, show=False)
    e = evaluate_predict(opt, Xtr, ytr, Xte, yte, train_sizes=(0.5, 1.0), repeats=2, show=False)
    assert ("precision", "Test") in e.report.columns and "accuracy" in e.report.index
    assert np.allclose(e.confusion.loc["Test"].sum(axis=1), 100, atol=0.2)
    assert e.plot_confusion() is not None
    assert set(e.roc["Sample"]) == {"Train", "Test"}
    assert list(e.threshold_summary.index) == ["Default (0.5)", "Sensitivity = Specificity", "Max Youden J"]
    assert len(e.learning_curve) == 2 and e.learning_metric == "Balanced Accuracy"
    for f in (e.plot_roc, e.plot_learning_curve, e.plot_thresholds):
        assert f() is not None
    ens = model_ensemble([m, "dt"], Xtr, ytr, show=False)
    e2 = evaluate_predict(ens, Xtr, ytr, Xte, yte, learning_curve=False, show=False)
    assert e2.learning_curve is None and e2.report is not None


def test_evaluate_multiclass_and_regression(multi, reg):
    X, y = multi
    Xtr, ytr, Xte, yte = _split(X, y)
    m = model_train(Xtr, ytr, "rf", show=False)
    e = evaluate_predict(m, Xtr, ytr, Xte, yte, train_sizes=(0.5, 1.0), repeats=1, show=False)
    assert set(e.roc["Class"]) == {"a", "b", "c"} and e.thresholds is None
    assert list(e.class_auc.columns) == ["Train", "Test"] and len(e.true_class_probability) == len(yte)
    assert e.plot_roc() is not None and e.plot_true_class() is not None
    assert {"a", "b", "c"} <= set(e.report.index) and e.learning_metric == "Balanced Accuracy"
    assert e.confusion.loc["Train"].shape == (3, 3)
    X, y = reg
    Xtr, ytr, Xte, yte = _split(X, y, 150)
    r = model_train(Xtr, ytr, "ridge", show=False)
    er = evaluate_predict(r, Xtr, ytr, Xte, yte)  # con salida (comprueba la cabecera de regresión)
    assert er.report is None and er.confusion is None and er.learning_curve is None and "SMAPE" in er.metrics.columns
    pr = predict_model(r, Xte, yte)
    assert "Prob" not in " ".join(pr.predictions.columns)


def test_preprocessor_raw_data():
    df = pd.DataFrame({"num": np.r_[np.arange(80.0), [np.nan] * 20], "cat": ["a", "b"] * 50,
                       "y": [0] * 70 + [1] * 30})
    df = df.sample(frac=1, random_state=0)
    X, y = df[["num", "cat"]], df["y"]
    m = model_train(X.iloc[:70], y.iloc[:70], "ada", preprocessor=make_preprocessor(X), show=False)
    e = evaluate_predict(m, X.iloc[:70], y.iloc[:70], X.iloc[70:], y.iloc[70:], train_sizes=(0.6, 1.0),
                         show=False)
    assert e.metrics.shape[0] == 3
