import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes, load_iris, make_classification
from sklearn.linear_model import LogisticRegression

from ml4legos import (
    ClassificationExperiment,
    Leaderboard,
    RegressionExperiment,
    compare_models,
    list_models,
    register_metric,
    register_model,
)
from ml4legos.contrib import MyTransformer


@pytest.fixture
def df_binary():
    X, y = make_classification(n_samples=200, n_features=5, random_state=0)
    df = pd.DataFrame(X, columns=[f"x{i}" for i in range(5)])
    df["color"] = np.random.default_rng(0).choice(["red", "green", None], size=200)
    df.loc[::17, "x0"] = np.nan
    df["y"] = y
    return df


@pytest.fixture
def df_regression():
    return load_diabetes(as_frame=True).frame


def test_setup_infers_types(df_binary):
    exp = ClassificationExperiment(target="y", seed=1, folds=3).setup(df_binary)
    assert "color" in exp.categorical_columns
    assert "x0" in exp.numeric_columns
    assert len(exp.X_train) == 140
    assert exp.summary().loc["Task", "Value"] == "classification"


def test_compare_models_classification(df_binary):
    exp = ClassificationExperiment(target="y", seed=1, folds=3).setup(df_binary)
    res = exp.compare_models(include=["lr", "dt", "rf"])
    assert isinstance(res, Leaderboard)
    table = res.table()
    assert set(table.index) == {"lr", "dt", "rf"}
    assert {"Accuracy", "AUC", "F1", "Time (s)"} <= set(table.columns)
    assert table["Accuracy"].is_monotonic_decreasing
    assert res.best.predict(exp.X_test).shape == (len(exp.X_test),)


def test_compare_models_multiclass():
    df = load_iris(as_frame=True).frame
    exp = ClassificationExperiment(target="target", seed=0, folds=3).setup(df)
    res = exp.compare_models(include=["lr", "knn"])
    assert res.table()["AUC"].between(0, 1).all()


def test_regression_sorts_by_error(df_regression):
    exp = RegressionExperiment(target="target", seed=0, folds=3).setup(df_regression)
    res = exp.compare_models(exclude=["gbr", "rf"], sort="RMSE", n_select=2)
    table = res.table()
    assert len(res.top) == 2
    assert table["RMSE"].is_monotonic_increasing
    assert (table["RMSE"] > 0).all()


def test_free_function_without_experiment(df_regression):
    X, y = df_regression.drop(columns="target"), df_regression["target"]
    res = compare_models(X, y, "regression", include=["lr", "ridge"], folds=3, seed=0)
    assert set(res.table().index) == {"lr", "ridge"}


def test_custom_model_and_metric(df_binary):
    register_model("lr_c01", "LR C=0.1", lambda s: LogisticRegression(C=0.1),
                   "classification", overwrite=True)
    register_metric("Error", lambda yt, yp: float(np.mean(yt != yp)), "classification",
                    greater_is_better=False, overwrite=True)
    exp = ClassificationExperiment(
        target="y", seed=1, folds=3, custom_steps=[("mine", MyTransformer())]
    ).setup(df_binary)
    table = exp.compare_models(include=["lr_c01"]).table()
    assert table.loc["lr_c01", "Error"] == pytest.approx(
        1 - table.loc["lr_c01", "Accuracy"], abs=1e-3
    )
    assert "lr_c01" in list_models("classification").index


def test_clear_errors(df_binary):
    with pytest.raises(RuntimeError, match="setup"):
        ClassificationExperiment(target="y").compare_models()
    with pytest.raises(KeyError, match="does_not_exist"):
        ClassificationExperiment(target="does_not_exist").setup(df_binary)
    with pytest.raises(ValueError, match="classification"):
        list_models("clasificacion")
