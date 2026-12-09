import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression
from sklearn.ensemble import RandomForestClassifier

from ml4legos import TrainedModel, cv_models, make_preprocessor, model_ensemble, model_train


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


def test_model_train_catalog(binary):
    X, y = binary
    m = model_train(X, y, "rf", seed=0, show=False)
    assert isinstance(m, TrainedModel) and m.task == "binary" and m.id == "rf"
    assert set(m.predict(X)) <= {"yes", "no"}
    P = m.predict_proba(X)
    assert list(P.columns) == ["no", "yes"] and np.allclose(P.sum(axis=1), 1)
    assert m.metrics.loc["rf", "Accuracy"] == 1.0
    assert "n_estimators" in m.get_params() and m.get_params()["class_weight"] is not None
    assert not hasattr(m.unfitted()[-1], "estimators_")  # sin entrenar


def test_model_train_custom_and_preprocessor():
    df = pd.DataFrame({"num": np.r_[np.arange(80.0), [np.nan] * 20], "cat": ["a", "b"] * 50,
                       "y": [0] * 70 + [1] * 30})
    X, y = df[["num", "cat"]], df["y"]
    m = model_train(X, y, RandomForestClassifier(n_estimators=20, random_state=0),
                    preprocessor=make_preprocessor(X), show=False)
    assert m.id == "custom" and m.class_weights is None
    assert "preprocessor" in m.pipeline.named_steps
    assert len(m.predict(X)) == 100
    # combinación y validación cruzada con datos sin preprocesar
    m2 = model_train(X, y, "dt", preprocessor=make_preprocessor(X), show=False)
    ens = model_ensemble([m, m2], X, y, show=False)
    assert ens.has_preprocessor
    cv = cv_models(X, y, models=[m, ens], folds=3, plot=False, show=False)
    assert len(cv.table) == 2


def test_model_train_regression_and_errors(reg):
    X, y = reg
    m = model_train(X, y, "ridge", show=False)
    assert m.task == "regression" and m.predict(X).dtype == float
    with pytest.raises(ValueError, match="clasificación"):
        m.predict_proba(X)
    with pytest.raises(ValueError, match="desconocid"):
        model_train(X, y, "nope", show=False)


def test_ensemble_voting_binary(binary):
    X, y = binary
    m1 = model_train(X, y, "lr", seed=0, show=False)
    m2 = model_train(X, y, "gbc", seed=0, show=False)  # pesos como sample_weight
    e = model_ensemble([m1, m2, "nb"], X, y, seed=0, show=False)
    assert e.id == "voting" and "soft" in e.name
    assert list(e.metrics.index) == ["lr", "gbc", "nb", "voting"]
    assert set(e.predict(X)) <= {"yes", "no"}
    h = model_ensemble([m1, "svm_linear"], X, y, show=False)  # sin probabilidades: hard
    assert "hard" in h.name
    with pytest.raises(ValueError, match="soft"):
        model_ensemble([m1, "svm_linear"], X, y, voting="soft", show=False)


def test_ensemble_stacking_multiclass_and_regression(multi, reg):
    X, y = multi
    e = model_ensemble(["lr", "rf", "knn"], X, y, method="stacking", seed=0, show=False)
    assert e.task == "multiclass" and set(e.predict(X)) <= {"a", "b", "c"}
    assert "Balanced Accuracy" in e.metrics.columns
    Xr, yr = reg
    v = model_ensemble(["lr", "dt"], Xr, yr, weights=[2, 1], show=False)
    s = model_ensemble(["lr", "dt"], Xr, yr, method="stacking", seed=0, show=False)
    assert v.task == s.task == "regression" and "SMAPE" in v.metrics.columns
    with pytest.raises(ValueError, match="dos modelos"):
        model_ensemble(["lr"], Xr, yr, show=False)


def test_cv_models_with_trained_models(binary):
    X, y = binary
    m1 = model_train(X, y, "lr", seed=0, show=False)
    e = model_ensemble([m1, "rf"], X, y, seed=0, show=False)
    res = cv_models(X, y, models=[m1, e, "knn"], folds=3, seed=0, show=False, plot=False)
    assert set(res.table.index) == {"lr", "voting", "knn"}
    assert res.table.loc["voting", "Model"].startswith("Voting")
